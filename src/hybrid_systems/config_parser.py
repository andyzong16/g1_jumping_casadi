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
                                 desired_pos: Dict[str, np.ndarray] = None) -> Domain:
        """Create a domain from configuration."""
        domain_config = config['domain']
        
        config_desired_pos = domain_config.get('desired_pos', {})
        if desired_pos is None:
            desired_pos = config_desired_pos
        else:
            desired_pos = {**config_desired_pos, **desired_pos}
        
        if len(desired_pos) != len(domain_config['contact_frames']):
            raise ValueError("Length of desired_pos must match length of contact_frames")
        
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
                    target_type = constraint_config.get('target_type', 'joint')
                    if target_type == 'joint':
                        target_joints = constraint_config.get('target_joints', [])
                        # Handle "all" case - use all actuated joints
                        if target_joints == "all":
                            n_constraints = self.robot.nj_act
                        else:
                            n_constraints = len(target_joints)
                    else:  # frame
                        n_constraints = 3  # x, y, z for frame constraints
                    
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
                    constraint_config, domain, x0, desired_pos, reference
                )
                if constraint:
                    active_nodes = constraint_config.get('active_nodes', 'all')
                    if isinstance(constraint, list):
                        for c in constraint:
                            domain.add_constraint(c, active_nodes)
                    else:
                        domain.add_constraint(constraint, active_nodes)
        
        for cost_config in domain_config.get('costs', []):
            if cost_config.get('enabled', True):
                cost = self._create_cost_from_config(cost_config, domain, x0, reference)
                if cost:
                    active_nodes = cost_config.get('active_nodes', 'all')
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
            impact_constraint = DiscreteMap(
                name="impact",
                robot=from_domain.robot,
                frame=to_domain.contact_frames[0],
                relabel_matrix=edge_config.get('relabel_matrix'),
                index_key=from_domain.index_key,
                contact_frames=to_domain.contact_frames
            )
            edge.add_constraint(impact_constraint)
        
        return edge
    
    def create_hybrid_system_from_config(self, config: Dict, 
                                        relabel_matrix: Dict[str, np.ndarray] = None,
                                        desired_pos: Dict[str, np.ndarray] = None) -> HybridSystem:
        """Create a complete hybrid system from configuration."""
        hybrid_system = HybridSystem()
        
        domains = {}
        domain = self.create_domain_from_config(config, desired_pos)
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

    def _create_generic_constraint(self, config: Dict, domain: Domain, x0: np.ndarray,
                                   desired_pos: Dict[str, np.ndarray], reference: Dict,
                                   constraint_class: type):
        """Generic factory for creating constraints using introspection."""
        sig = inspect.signature(constraint_class.__init__)
        params = sig.parameters

        kwargs = {}
        
        context_args = {
            'name': config.get('name'),
            'robot': self.robot,
            'index_key': domain.index_key,
            'x0': x0,
            'desired_pos': desired_pos,
            'reference': reference,
            'config': config,
            'domain': domain,
        }
        
        for param_name in params:
            if param_name == 'self' or param_name == 'kwargs':
                continue
            
            if param_name in context_args:
                kwargs[param_name] = context_args[param_name]
            elif param_name in config:
                value = config[param_name]
                if isinstance(value, list) and not isinstance(value[0], str):
                     value = np.array(value)
                kwargs[param_name] = value

        return constraint_class(**kwargs)
    
    # Constraint factory methods
    def _create_torque_limit_constraint(self, config: Dict, domain: Domain, **kwargs):
        """Create torque limit constraint."""
        if hasattr(self.robot, 'torque_lims') and self.robot.torque_lims is not None:
            lb = -self.robot.torque_lims[self.robot.FLOATING_VEL:]
            ub = self.robot.torque_lims[self.robot.FLOATING_VEL:]
        else:
            bounds = domain.config_bounds.get('torque', {})
            lb = bounds.get('lower', -1.0)
            ub = bounds.get('upper', 1.0)
            lb = lb * np.ones(self.robot.nj_act)
            ub = ub * np.ones(self.robot.nj_act)
        
        return TorqueLimitConstraint(
            name=config['name'],
            lb=lb,
            ub=ub,
            index_key=domain.index_key
        )
    
    def _create_velocity_limit_constraint(self, config: Dict, domain: Domain, **kwargs):
        """Create velocity limit constraint."""
        bounds = domain.config_bounds.get('velocity', {})
        lb = bounds.get('lower', -1.0)
        ub = bounds.get('upper', 1.0)
        
        return VelocityLimitConstraint(
            name=config['name'],
            robot=self.robot,
            lb=lb * np.ones(self.robot.nj_act),
            ub=ub * np.ones(self.robot.nj_act),
            index_key=domain.index_key
        )
    
    def _create_dynamics_constraint(self, config: Dict, domain: Domain, **kwargs):
        """Create dynamics constraint."""
        return DynamicsConstraint(
            name=config['name'],
            robot=self.robot,
            index_key=domain.index_key,
            parameters={
                "nodes": domain.num_nodes,
                "contact_frames": domain.contact_frames
            }
        )
    
    def _create_base_limit_constraint(self, config: Dict, domain: Domain, **kwargs):
        """Create base limit constraint."""
        base_bounds = domain.config_bounds.get('base', {})
        lower_bound = np.array(base_bounds.get('lower', [-1.4, -1.0, -0.5]))
        upper_bound = np.array(base_bounds.get('upper', [-1.25, 1.0, 0.5]))
        
        return BaseLimitConstraints(
            name=config['name'],
            robot=self.robot,
            index_key=domain.index_key,
            lower_bound=lower_bound,
            upper_bound=upper_bound
        )
    
    def _create_domain_time_constraint(self, config: Dict, domain: Domain, **kwargs):
        """Create domain time constraint."""
        time_bounds = domain.config_bounds.get('domain_time', {})
        min_time = time_bounds.get('min_time', 0.5)
        max_time = time_bounds.get('max_time', 0.5)
        
        return DomainTimeConstraint(
            name=config['name'],
            min_time=min_time,
            max_time=max_time,
            index_key=domain.index_key
        )
    
    def _create_friction_cone_constraint(self, config: Dict, domain: Domain, **kwargs):
        """Create friction cone constraint."""
        friction_bounds = domain.config_bounds.get('friction_cone', {})
        mu = friction_bounds.get('mu', 0.5)
        
        return FrictionConeConstraint(
            name=config['name'],
            robot=self.robot,
            index_key=domain.index_key,
            parameters={
                "contact_frames": domain.contact_frames,
                "mu": mu
            }
        )
    
    def _create_holonomic_constraint(self, config: Dict, domain: Domain, 
                                     desired_pos: Dict[str, np.ndarray], **kwargs):
        """Create holonomic constraint."""
        if not desired_pos:
            print("Warning: desired_pos not provided for holonomic constraint")
            return None
        
        constraints = []
        for frame in domain.contact_frames:
            if frame in desired_pos:
                constraint = HolonomicConstraint(
                    name=f"{config['name']}_{frame}",
                    robot=self.robot,
                    frame=frame,
                    index_key=domain.index_key,
                    desired_pos=desired_pos[frame]
                )
                constraints.append(constraint)
        
        return constraints
    
    def _create_contact_force_limit_constraint(self, config: Dict, domain: Domain, **kwargs):
        """Create contact force limit constraint."""
        contact_frame = config.get('contact_frame')
        if not contact_frame:
            print("Warning: contact_frame not specified for contact_force_limit constraint")
            return None
        
        force_bounds = domain.config_bounds.get('contact_force', {})
        lb = np.array(force_bounds.get('lower', [-100, -100, 0.0]))
        ub = np.array(force_bounds.get('upper', [100, 100, 1000]))
        
        return ContactForceLimitConstraint(
            name=config['name'],
            contact_frame=contact_frame,
            lb=lb,
            ub=ub,
            index_key=domain.index_key
        )

    def _create_joint_limit_constraint(self, config: Dict, domain: Domain, **kwargs):
        """Create joint limit constraint with optional custom modifications."""
        constraint = JointLimitConstraints(
            name=config['name'], robot=self.robot, index_key=domain.index_key
        )
        
        # Apply custom modifications if specified in config
        if 'custom_limits' in config:
            custom_limits = config['custom_limits']
            for limit_config in custom_limits:
                lb = limit_config.get('lb')
                ub = limit_config.get('ub')
                
                # Handle joint group names (e.g., "arm", "leg", "waist")
                if 'joint_group' in limit_config:
                    group_name = limit_config['joint_group']
                    if hasattr(self.robot, f'{group_name}_idx'):
                        joint_indices = getattr(self.robot, f'{group_name}_idx')
                        constraint.set_joint_limits_by_index(joint_indices, lb, ub)
                    else:
                        print(f"Warning: Joint group '{group_name}' not found in robot")
                
                # Handle direct joint indices
                elif 'joint_indices' in limit_config:
                    joint_indices = limit_config['joint_indices']
                    constraint.set_joint_limits_by_index(joint_indices, lb, ub)
                
                else:
                    print(f"Warning: Neither 'joint_group' nor 'joint_indices' specified in limit config")
        
        return constraint


def create_hybrid_system_from_config_file(config_path: Union[str, Path], 
                                         robot: Robot, x0: np.ndarray, 
                                         desired_pos: Dict[str, np.ndarray] = None) -> HybridSystem:
    """Convenience function to create hybrid system from config file."""
    parser = ConfigParser(robot)
    config = parser.load_config(config_path)
    return parser.create_hybrid_system_from_config(config, x0, desired_pos) 