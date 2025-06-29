import yaml
import numpy as np
from typing import Dict, Union
from pathlib import Path
import inspect
import functools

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
    
    def load_config(self, config_path: Union[str, Path]) -> Dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as file:
            return yaml.safe_load(file)
    
    def create_domain_from_config(self, config: Dict,
                                 desired_pos: Dict[str, np.ndarray] = None,
                                 desired_ori: Dict[str, np.ndarray] = None) -> Domain:
        """Create a domain from configuration."""
        domain_config = config['domain']
        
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
            num_nodes=domain_config['num_nodes'],
            robot=self.robot,
            contact_frames=domain_config['contact_frames'],
            x_guess=x0,
            force_dof=domain_config.get('force_dof', 3)
        )
        
        # TODO: need to check if virtual constraints are used, if so add bezier coefficients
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
        
        domain.index_key = domain.generate_variable_idx_dict(
            auxiliary_variables=aux_vars
        )
        
        domain.config_bounds = domain_config.get('bounds', {})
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
        
        return edge
    
    def create_hybrid_system_from_config(self, config: Dict, 
                                        relabel_matrix: Dict[str, np.ndarray] = None,
                                        desired_pos: Dict[str, np.ndarray] = None,
                                        desired_ori: Dict[str, np.ndarray] = None) -> HybridSystem:
        """Create a complete hybrid system from configuration."""
        hybrid_system = HybridSystem()
        
        domains = {}
        domain = self.create_domain_from_config(config, desired_pos, desired_ori)
        domains[domain.name] = domain
        hybrid_system.add_domain(domain)
        
        for edge_config in config.get('edges', []):
            if edge_config.get('enabled', True):
                edge_config['relabel_matrix'] = relabel_matrix[edge_config['name']]
                edge = self.create_edge_from_config(edge_config, domains)
                hybrid_system.add_edge(edge)
        
        domain_sequence = config.get('hybrid_system', {}).get(
            'domain_sequence', []
        )
        if domain_sequence:
            hybrid_system.set_domain_sequence(domain_sequence)
        
        return hybrid_system
    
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
        
        return self.constraint_factories[constraint_type](
            robot=self.robot,
            config=constraint_config, 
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
        
        return self.cost_factories[cost_type](
            robot=self.robot,
            config=cost_config, 
            domain=domain, 
            x0=x0, 
            reference=reference
        )

    def _parse_active_nodes(self, active_nodes_spec, num_nodes):
        """Parse active_nodes specification into a list of node indices.
        
        Args:
            active_nodes_spec: Can be:
                - "all": all nodes [0, 1, 2, ..., num_nodes-1]
                - "first": only first node [0]
                - "last": only last node [num_nodes-1]
                - "all_except_first": all nodes except first [1, 2, ..., num_nodes-1]
                - "all_except_last": all nodes except last [0, 1, ..., num_nodes-2]
                - "all_except_ends": all nodes except first and last [1, 2, ..., num_nodes-2]
                - list of integers: specific node indices
            num_nodes: Total number of nodes in the domain
            
        Returns:
            List of active node indices
        """
        if isinstance(active_nodes_spec, list):
            return active_nodes_spec
        elif isinstance(active_nodes_spec, str):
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
            else:
                print(f"Warning: Unknown active_nodes specification '{active_nodes_spec}', using 'all'")
                return list(range(num_nodes))
        else:
            print(f"Warning: Invalid active_nodes specification '{active_nodes_spec}', using 'all'")
            return list(range(num_nodes))

def create_hybrid_system_from_config_file(config_path: Union[str, Path], 
                                         robot: Robot, x0: np.ndarray, 
                                         desired_pos: Dict[str, np.ndarray] = None,
                                         desired_ori: Dict[str, np.ndarray] = None) -> HybridSystem:
    """Convenience function to create hybrid system from config file."""
    parser = ConfigParser(robot)
    config = parser.load_config(config_path)
    return parser.create_hybrid_system_from_config(config, x0, desired_pos, desired_ori) 