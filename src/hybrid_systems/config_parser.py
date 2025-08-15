import yaml
import numpy as np
from typing import Dict, Union, Any
from pathlib import Path
import inspect
import functools

from src.constraints.dynamics.take_off import TakeOff
from src.hybrid_systems.hybrid_systems import Domain, Edge, HybridSystem
from src.robot import Robot

# Import all constraint types
from src.constraints import (
    DiscreteMap,
    CONSTRAINT_FACTORY_MAP
)

# Import all cost types
from src.cost import COST_FACTORY_MAP

class ConfigParser:
    """Parser for YAML configuration files to create hybrid systems."""
    
    def __init__(self, robot: Robot):
        """Initialize parser with robot instance."""
        self.robot = robot
        self.constraint_factories = CONSTRAINT_FACTORY_MAP
        self.cost_factories = COST_FACTORY_MAP
        self.global_config = {}  # Store global configuration for parameter resolution
    
    def load_config(self, config_path: Union[str, Path]) -> Dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        
        # Store global configuration for parameter resolution
        self.global_config = config
        return config
    
    def resolve_parameter_reference(self, value: Any) -> Any:
        """Resolve parameter references in the format 'section.parameter'.
        
        Args:
            value: The value to resolve. If it's a string starting with a section name,
                   it will be resolved from the global config.
                   
        Returns:
            The resolved value from the global config or the original value.
        """
        if isinstance(value, str) and '.' in value:
            # Check if this is a parameter reference
            parts = value.split('.')
            if len(parts) == 2:
                section, param = parts
                if section in self.global_config and param in self.global_config[section]:
                    return self.global_config[section][param]
                else:
                    print(f"Warning: Parameter reference '{value}' not found in config")
                    return value
            else:
                return value
        elif isinstance(value, list):
            # Check if this is a list with a single parameter reference
            if len(value) == 1 and isinstance(value[0], str) and '.' in value[0]:
                # This is a list containing a single parameter reference
                resolved_value = self.resolve_parameter_reference(value[0])
                # If the resolved value is already a list, return it directly
                if isinstance(resolved_value, list):
                    return resolved_value
                else:
                    # If it's not a list, wrap it in a list (for backward compatibility)
                    return [resolved_value]
            else:
                # Recursively resolve list elements
                return [self.resolve_parameter_reference(item) for item in value]
        else:
            return value
    
    def resolve_config_parameters(self, config: Dict) -> Dict:
        """Recursively resolve all parameter references in a configuration dictionary.
        
        Args:
            config: Configuration dictionary that may contain parameter references
            
        Returns:
            Configuration dictionary with all parameter references resolved
        """
        resolved_config = {}
        
        for key, value in config.items():
            if isinstance(value, dict):
                resolved_config[key] = self.resolve_config_parameters(value)
            elif isinstance(value, list):
                resolved_config[key] = [self.resolve_parameter_reference(item) for item in value]
            else:
                resolved_config[key] = self.resolve_parameter_reference(value)
        
        return resolved_config
    
    def create_domain_from_config(self, config: Dict,
                                 domain_type: str = "coarse",
                                 desired_pos: Dict[str, np.ndarray] = None,
                                 desired_ori: Dict[str, np.ndarray] = None,
                                 domain_index: int = 0) -> Domain:
        """Create a domain from configuration."""
        domain_config = config['domains'][domain_index]
        
        config_desired_pos = domain_config.get('desired_pos', {})
        if desired_pos is None:
            desired_pos = config_desired_pos
        else:
            desired_pos = {**config_desired_pos, **desired_pos}
        
        config_desired_ori = domain_config.get('desired_ori', {})
        if desired_ori is None:
            desired_ori = config_desired_ori
        else:
            desired_ori = {**config_desired_ori, **desired_ori}
        
        if len(desired_pos) != len(domain_config['contact_frames']):
            raise ValueError("Length of desired_pos must match length of contact_frames")
        
        if len(desired_ori) != len(domain_config['contact_frames']):
            raise ValueError("Length of desired_ori must match length of contact_frames")
        
        reference = domain_config.get('reference', {})
        x0_list = reference.get('initial_guess', [])
        x0 = np.concatenate((x0_list, np.zeros(self.robot.nv)))

        domain = Domain(
            name=domain_config['name'],
            num_nodes=domain_config['num_nodes'] if domain_type == 'coarse' else domain_config['fine_nodes'],
            robot=self.robot,
            contact_frames=domain_config['contact_frames'],
            x_guess=x0,
            force_dof=domain_config.get('force_dof', 3)
        )
        
        aux_vars = {"T": 1}
        
        # Check if virtual constraints are used and add Bezier coefficients
        if 'constraints' in domain_config:
            for constraint_config in domain_config['constraints']:
                if constraint_config.get('type') == 'virtual_constraint':
                    # Add Bezier coefficients for virtual constraints
                    target_joints = constraint_config.get('target_joints', [])
                    # Handle "all" case - use all actuated joints
                    if target_joints == "all":
                        n_constraints = self.robot.nj_act
                    else:
                        n_constraints = len(target_joints)
                    
                    bezier_degree = constraint_config.get('bezier_degree', 5)
                    
                    # Calculate number of coefficients needed
                    n_coefficients = n_constraints * (bezier_degree + 1)
                    aux_vars["bezier_coeffs"] = n_coefficients
                
                elif constraint_config.get('type') == 'mixed_virtual_constraint':
                    # Add Bezier coefficients for mixed virtual constraints
                    constraint_specs = constraint_config.get('constraint_specs', [])
                    n_constraints = 0
                    
                    for spec in constraint_specs:
                        if spec["type"] == "joint":
                            n_constraints += len(spec["joint_names"])
                        elif spec["type"] in ["ee_pos", "ee_ori", "com_pos"]:
                            axes = spec.get("axes", [0, 1, 2])
                            n_constraints += len(axes)
                    
                    bezier_degree = constraint_config.get('bezier_degree', 5)
                    
                    # Calculate number of coefficients needed
                    n_coefficients = n_constraints * (bezier_degree + 1)
                    aux_vars["bezier_coeffs"] = n_coefficients
        
        domain.index_key = domain.generate_variable_idx_dict(
            auxiliary_variables=aux_vars
        )
        
        domain.config_reference = reference
        
        for constraint_config in domain_config.get('constraints', []):
            if constraint_config.get('enabled', True):
                constraint = self._create_constraint_from_config(
                    constraint_config, domain, x0, desired_pos, desired_ori, reference
                )
                if constraint:
                    active_nodes_spec = constraint_config.get('active_nodes', 'all')
                    active_nodes = self._parse_active_nodes(active_nodes_spec, domain.num_nodes)
                    if isinstance(constraint, list):
                        for c in constraint:
                            domain.add_constraint(c, active_nodes)
                    else:
                        domain.add_constraint(constraint, active_nodes)
        
        for cost_config in domain_config.get('costs', []):
            if cost_config.get('enabled', True):
                cost = self._create_cost_from_config(cost_config, domain, x0, reference)
                if cost:
                    active_nodes_spec = cost_config.get('active_nodes', 'all')
                    active_nodes = self._parse_active_nodes(active_nodes_spec, domain.num_nodes)
                    domain.add_cost(cost, active_nodes)
        
        return domain
    
    def create_edge_from_config(self, edge_config: Dict, 
                               domains: Dict[str, Domain]) -> Edge:
        """Create an edge from configuration."""
        from_domain = domains[edge_config['from_domain']]
        to_domain = domains[edge_config['to_domain']]
        
        edge = Edge(
            name=edge_config['name'],
            from_domain=from_domain,
            to_domain=to_domain
        )
        
        if edge_config.get('type') == 'impact':
            relaxation = edge_config.get('relaxation') if 'relaxation' in edge_config else 0.0
            impact_constraint = DiscreteMap(
                name="impact",
                robot=from_domain.robot,
                frame=to_domain.contact_frames[0],
                relaxation=relaxation,
                relabel_matrix=edge_config.get('relabel_matrix'),
                index_key=from_domain.index_key,
                contact_frames=to_domain.contact_frames
            )
            edge.add_constraint(impact_constraint)
        elif edge_config.get('type') == 'take_off':
            relaxation = edge_config.get('relaxation') if 'relaxation' in edge_config else 0.0
            take_off_constraint = TakeOff(
                name="take_off",
                robot=from_domain.robot,
                relaxation=relaxation,
                relabel_matrix=edge_config.get('relabel_matrix'),
                index_key=from_domain.index_key,
            )
            edge.add_constraint(take_off_constraint)
        else:
            raise ValueError("Edge type does not match any options!")
        return edge
    
    def create_hybrid_system_from_config(self, config: Dict, 
                                        relabel_matrix: Dict[str, np.ndarray] = None,
                                        desired_pos: Dict[str, np.ndarray] = None,
                                        desired_ori: Dict[str, np.ndarray] = None) -> list[HybridSystem]:
        """Create a complete hybrid system from configuration."""
        domain_type = "coarse"

        hybrid_system_coarse = HybridSystem()

        domains = {}
        # Create domains from the list
        for i, domain_config in enumerate(config['domains']):
            domain = self.create_domain_from_config(config, domain_type, desired_pos, desired_ori, i)
            domains[domain.name] = domain
            hybrid_system_coarse.add_domain(domain)
        
        for edge_config in config.get('edges', []):
            if edge_config.get('enabled', True):
                edge_config['relabel_matrix'] = relabel_matrix[edge_config['type']]
                edge = self.create_edge_from_config(edge_config, domains)
                hybrid_system_coarse.add_edge(edge)
        
        domain_sequence = config.get('hybrid_system', {}).get(
            'domain_sequence', []
        )
        if domain_sequence:
            hybrid_system_coarse.set_domain_sequence(domain_sequence)

        # Check if any domain has fine_nodes defined
        has_fine_nodes = any(domain_config.get("fine_nodes", None) is not None 
                           for domain_config in config['domains'])
        
        if has_fine_nodes:
            domain_type = "fine"

            hybrid_system_fine = HybridSystem()

            domains = {}
            # Create fine domains from the list
            for i, domain_config in enumerate(config['domains']):
                domain = self.create_domain_from_config(config, domain_type, desired_pos, desired_ori, i)
                domains[domain.name] = domain
                hybrid_system_fine.add_domain(domain)

            for edge_config in config.get('edges', []):
                if edge_config.get('enabled', True):
                    edge_config['relabel_matrix'] = relabel_matrix[edge_config['name']]
                    edge = self.create_edge_from_config(edge_config, domains)
                    hybrid_system_fine.add_edge(edge)

            domain_sequence = config.get('hybrid_system', {}).get(
                'domain_sequence', []
            )
            if domain_sequence:
                hybrid_system_fine.set_domain_sequence(domain_sequence)

            return [hybrid_system_coarse, hybrid_system_fine]

        else:
            return [hybrid_system_coarse]
    
    def _create_constraint_from_config(self, constraint_config: Dict, 
                                      domain: Domain, x0: np.ndarray, 
                                      desired_pos: Dict[str, np.ndarray] = None,
                                      desired_ori: Dict[str, np.ndarray] = None,
                                      reference: Dict = None):
        """Create a constraint from configuration."""
        constraint_type = constraint_config['type']
        
        if constraint_type not in self.constraint_factories:
            print(f"Warning: Unknown constraint type '{constraint_type}'")
            return None
        
        # Resolve parameter references in the constraint config
        resolved_config = self.resolve_config_parameters(constraint_config)
        
        return self.constraint_factories[constraint_type](
            robot=self.robot,
            config=resolved_config, 
            domain=domain, 
            x0=x0, 
            desired_pos=desired_pos, 
            desired_ori=desired_ori,
            reference=reference
        )
    
    def _create_cost_from_config(self, cost_config: Dict, domain: Domain, 
                                x0: np.ndarray,
                                reference: Dict = None):
        """Create a cost from configuration."""
        cost_type = cost_config['type']
        
        if cost_type not in self.cost_factories:
            print(f"Warning: Unknown cost type '{cost_type}'")
            return None
        
        # Resolve parameter references in the cost config
        resolved_config = self.resolve_config_parameters(cost_config)
        
        return self.cost_factories[cost_type](
            robot=self.robot,
            config=resolved_config, 
            domain=domain, 
            x0=x0, 
            reference=reference
        )

    def _parse_active_nodes(self, active_nodes_spec, num_nodes):
        """Parse active nodes specification into list of node indices."""
        if active_nodes_spec == "all":
            return list(range(num_nodes))
        elif active_nodes_spec == "first":
            return [0]
        elif active_nodes_spec == "last":
            return [num_nodes - 1]
        elif active_nodes_spec == "all_except_first":
            return list(range(1, num_nodes))
        elif active_nodes_spec == "all_except_last":
            return list(range(num_nodes - 1))
        elif active_nodes_spec == "all_except_ends":
            return list(range(1, num_nodes - 1))
        elif active_nodes_spec == "second_to_last":
            return [num_nodes - 2]
        elif active_nodes_spec == "seventy_percent":
            return [int(num_nodes * 0.7)]
        elif isinstance(active_nodes_spec, list):
            return active_nodes_spec
        else:
            raise ValueError(f"Unknown active_nodes specification: {active_nodes_spec}")

    def get_optimization_settings(self, config: Dict, optimization_config_path: str = None) -> Dict:
        """Extract optimization settings from config file or separate optimization config.
        
        Args:
            config: Configuration dictionary loaded from YAML
            optimization_config_path: Path to separate optimization config file
            
        Returns:
            Dictionary containing optimization settings
        """
        # Default settings
        default_settings = {
            'method': 'standard',
            'warm_start': {
                'enabled': False,
                'coarse_nodes': 5,
                'fine_nodes': 20,
                'max_coarse_iterations': 500,
                'warm_start_factor': 4
            },
            'adaptive': {
                'enabled': False,
                'min_nodes': 5,
                'max_nodes': 30,
                'target_cost_improvement': 0.05,
                'max_iterations': 4
            },
            'solver': {
                'max_iterations': 3000,
                'constr_viol_tol': 1e-2,
                'expand': True
            }
        }
        
        # First, try to load from separate optimization config file
        if optimization_config_path:
            try:
                with open(optimization_config_path, 'r') as file:
                    optimization_config = yaml.safe_load(file)
                print(f"Loaded optimization settings from {optimization_config_path}")
                
                # Override defaults with optimization config
                if 'method' in optimization_config:
                    default_settings['method'] = optimization_config['method']
                
                if 'warm_start' in optimization_config:
                    default_settings['warm_start'].update(optimization_config['warm_start'])
                
                if 'adaptive' in optimization_config:
                    default_settings['adaptive'].update(optimization_config['adaptive'])
                
                if 'solver' in optimization_config:
                    default_settings['solver'].update(optimization_config['solver'])
                
                return default_settings
                
            except FileNotFoundError:
                print(f"Warning: Optimization config file {optimization_config_path} not found")
            except Exception as e:
                print(f"Warning: Error loading optimization config: {e}")
        
        # Fallback to config file optimization section
        optimization_config = config.get('optimization', {})
        
        # Override with config settings
        if 'method' in optimization_config:
            default_settings['method'] = optimization_config['method']
        
        if 'warm_start' in optimization_config:
            default_settings['warm_start'].update(optimization_config['warm_start'])
        
        if 'adaptive' in optimization_config:
            default_settings['adaptive'].update(optimization_config['adaptive'])
        
        if 'solver' in optimization_config:
            default_settings['solver'].update(optimization_config['solver'])
        
        return default_settings

    def get_optimization_strategy(self, strategy_name: str, optimization_config_path: str = None) -> Dict:
        """Get a specific optimization strategy from the config file.
        
        Args:
            strategy_name: Name of the strategy (e.g., 'conservative', 'aggressive', 'balanced')
            optimization_config_path: Path to optimization config file
            
        Returns:
            Dictionary containing strategy settings
        """
        if not optimization_config_path:
            print("Warning: No optimization config path provided")
            return {}
        
        try:
            with open(optimization_config_path, 'r') as file:
                optimization_config = yaml.safe_load(file)
            
            strategies = optimization_config.get('strategies', {})
            
            if strategy_name in strategies:
                strategy = strategies[strategy_name]
                print(f"Loaded optimization strategy: {strategy_name}")
                return strategy
            else:
                print(f"Warning: Strategy '{strategy_name}' not found in config")
                print(f"Available strategies: {list(strategies.keys())}")
                return {}
                
        except FileNotFoundError:
            print(f"Warning: Optimization config file {optimization_config_path} not found")
            return {}
        except Exception as e:
            print(f"Warning: Error loading optimization strategy: {e}")
            return {}


def create_hybrid_system_from_config_file(config_path: Union[str, Path], 
                                         robot: Robot, x0: np.ndarray, 
                                         desired_pos: Dict[str, np.ndarray] = None,
                                         desired_ori: Dict[str, np.ndarray] = None) -> HybridSystem:
    """Convenience function to create hybrid system from config file."""
    parser = ConfigParser(robot)
    config = parser.load_config(config_path)
    return parser.create_hybrid_system_from_config(config, x0, desired_pos, desired_ori) 