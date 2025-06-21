import yaml
import numpy as np
from typing import Dict, Union
from pathlib import Path

from src.hybrid_systems.hybrid_systems import Domain, Edge, HybridSystem
from src.robot import Robot

# Import all constraint types
from src.constraints.torque_limit import TorqueLimitConstraint
from src.constraints.velocity_limit import VelocityLimitConstraint
from src.constraints.dynamics import DynamicsConstraint
from src.constraints.joint_limit import JointLimitConstraints
from src.constraints.base_limit import BaseLimitConstraints
from src.constraints.fixed_state import FixedStateConstraint
from src.constraints.domain_time import DomainTimeConstraint
from src.constraints.friction_cone import FrictionConeConstraint
from src.constraints.holonomic import HolonomicConstraint
from src.constraints.frame_orientation import FrameOrientationConstraint
from src.constraints.impact import DiscreteMap
from src.constraints.contact_force_limit import ContactForceLimitConstraint

# Import all cost types
from src.cost.torque_cost import TorqueCost
from src.cost.configuration_cost import ConfigurationCost
from src.cost.velocity_cost import VelocityCost
from src.cost.force_cost import ForceCost

class ConfigParser:
    """Parser for YAML configuration files to create hybrid systems."""
    
    def __init__(self, robot: Robot):
        """Initialize parser with robot instance."""
        self.robot = robot
        self.constraint_factories = self._setup_constraint_factories()
        self.cost_factories = self._setup_cost_factories()
    
    def _setup_constraint_factories(self) -> Dict[str, callable]:
        """Setup factory functions for creating constraints."""
        return {
            "torque_limit": self._create_torque_limit_constraint,
            "velocity_limit": self._create_velocity_limit_constraint,
            "dynamics": self._create_dynamics_constraint,
            "joint_limit": self._create_joint_limit_constraint,
            "base_limit": self._create_base_limit_constraint,
            "fixed_state": self._create_fixed_state_constraint,
            "domain_time": self._create_domain_time_constraint,
            "friction_cone": self._create_friction_cone_constraint,
            "holonomic": self._create_holonomic_constraint,
            "frame_orientation": self._create_frame_orientation_constraint,
            "contact_force_limit": self._create_contact_force_limit_constraint,
        }
    
    def _setup_cost_factories(self) -> Dict[str, callable]:
        """Setup factory functions for creating costs."""
        return {
            "torque_cost": self._create_torque_cost,
            "configuration_cost": self._create_configuration_cost,
            "velocity_cost": self._create_velocity_cost,
            "force_cost": self._create_force_cost,
        }
    
    def load_config(self, config_path: Union[str, Path]) -> Dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as file:
            return yaml.safe_load(file)
    
    def create_domain_from_config(self, config: Dict,
                                 desired_pos: Dict[str, np.ndarray] = None) -> Domain:
        """Create a domain from configuration."""
        domain_config = config['domain']
        
        # Use desired_pos from config if available, otherwise use passed parameter
        config_desired_pos = domain_config.get('desired_pos', {})
        if desired_pos is None:
            desired_pos = config_desired_pos
        else:
            # Merge config desired_pos with passed desired_pos
            desired_pos = {**config_desired_pos, **desired_pos}
        
        #check the length of desired pos and length of contact frames
        if len(desired_pos) != len(domain_config['contact_frames']):
            raise ValueError("Length of desired_pos must match length of contact_frames")
        
        # Get reference values from config
        reference = domain_config.get('reference', {})
        x0 = reference.get('initial_guess', None)
        x0 = np.concatenate((x0, np.zeros(self.robot.nv)))
        # Create domain
        domain = Domain(
            name=domain_config['name'],
            num_nodes=domain_config['num_nodes'],
            robot=self.robot,
            contact_frames=domain_config['contact_frames'],
            x_guess=x0,
            force_dof=domain_config.get('force_dof', 3)
        )
        
        # Setup auxiliary variables
        aux_vars = {"T": 1}
        domain.index_key = domain.generate_variable_idx_dict(
            auxiliary_variables=aux_vars
        )
        
        # Store config bounds and reference in domain for constraint factories to access
        domain.config_bounds = domain_config.get('bounds', {})
        domain.config_reference = reference
        
        # Add constraints
        for constraint_config in domain_config.get('constraints', []):
            if constraint_config.get('enabled', True):
                constraint = self._create_constraint_from_config(
                    constraint_config, domain, x0, desired_pos, reference
                )
                if constraint:
                    active_nodes = constraint_config.get('active_nodes', 'all')
                    # Handle case where constraint is a list (e.g., holonomic constraints)
                    if isinstance(constraint, list):
                        for c in constraint:
                            domain.add_constraint(c, active_nodes)
                    else:
                        domain.add_constraint(constraint, active_nodes)
        
        # Add costs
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
        
        # Add impact constraint if it's an impact edge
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
        
        # Create domains
        domains = {}
        domain = self.create_domain_from_config(config, desired_pos)
        domains[domain.name] = domain
        hybrid_system.add_domain(domain)
        
        # Create edges
        for edge_config in config.get('edges', []):
            if edge_config.get('enabled', True):
                edge_config['relabel_matrix'] = relabel_matrix[edge_config['name']]
                edge = self.create_edge_from_config(edge_config, domains)
                hybrid_system.add_edge(edge)
        
        # Set domain sequence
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
            constraint_config, domain, x0, desired_pos, reference
        )
    
    def _create_cost_from_config(self, cost_config: Dict, domain: Domain, 
                                x0: np.ndarray,
                                reference: Dict = None):
        """Create a cost from configuration."""
        cost_type = cost_config['type']
        
        if cost_type not in self.cost_factories:
            print(f"Warning: Unknown cost type '{cost_type}'")
            return None
        
        return self.cost_factories[cost_type](cost_config, domain, x0, reference)
    
    # Constraint factory methods
    def _create_torque_limit_constraint(self, config: Dict, domain: Domain, 
                                       x0: np.ndarray, 
                                       desired_pos: Dict[str, np.ndarray] = None,
                                       reference: Dict = None):
        """Create torque limit constraint."""
        # Use URDF torque limits, fallback to config bounds, then defaults
        if hasattr(self.robot, 'torque_lims') and self.robot.torque_lims is not None:
            # Use URDF torque limits for actuated joints
            lb = -self.robot.torque_lims[self.robot.FLOATING_VEL:]  # Skip floating base
            ub = self.robot.torque_lims[self.robot.FLOATING_VEL:]
        else:
            # Fallback to config bounds or defaults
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
    

    def _create_velocity_limit_constraint(self, config: Dict, domain: Domain, 
                                         x0: np.ndarray, 
                                         desired_pos: Dict[str, np.ndarray] = None,
                                         reference: Dict = None):
        """Create velocity limit constraint."""
        # Use config bounds or defaults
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
    
    def _create_dynamics_constraint(self, config: Dict, domain: Domain, 
                                   x0: np.ndarray, 
                                   desired_pos: Dict[str, np.ndarray] = None,
                                   reference: Dict = None):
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
    
    def _create_joint_limit_constraint(self, config: Dict, domain: Domain, 
                                      x0: np.ndarray, 
                                      desired_pos: Dict[str, np.ndarray] = None,
                                      reference: Dict = None):
        """Create joint limit constraint."""
        # JointLimitConstraints already uses URDF joint limits
        return JointLimitConstraints(
            name=config['name'],
            robot=self.robot,
            index_key=domain.index_key
        )
    
    def _create_base_limit_constraint(self, config: Dict, domain: Domain, 
                                     x0: np.ndarray, 
                                     desired_pos: Dict[str, np.ndarray] = None,
                                     reference: Dict = None):
        """Create base limit constraint."""
        # Use config bounds or defaults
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
    
    def _create_fixed_state_constraint(self, config: Dict, domain: Domain, 
                                      x0: np.ndarray, 
                                      desired_pos: Dict[str, np.ndarray] = None,
                                      reference: Dict = None):
        """Create fixed state constraint."""
        return FixedStateConstraint(
            name=config['name'],
            x0=x0,
            index_key=domain.index_key
        )
    
    def _create_domain_time_constraint(self, config: Dict, domain: Domain, 
                                      x0: np.ndarray, 
                                      desired_pos: Dict[str, np.ndarray] = None,
                                      reference: Dict = None):
        """Create domain time constraint."""
        # Use config bounds or defaults
        time_bounds = domain.config_bounds.get('domain_time', {})
        min_time = time_bounds.get('min_time', 0.5)
        max_time = time_bounds.get('max_time', 0.5)
        
        return DomainTimeConstraint(
            name=config['name'],
            min_time=min_time,
            max_time=max_time,
            index_key=domain.index_key
        )
    
    def _create_friction_cone_constraint(self, config: Dict, domain: Domain, 
                                        x0: np.ndarray, 
                                        desired_pos: Dict[str, np.ndarray] = None,
                                        reference: Dict = None):
        """Create friction cone constraint."""
        # Use config bounds or defaults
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
                                    x0: np.ndarray, 
                                    desired_pos: Dict[str, np.ndarray] = None,
                                    reference: Dict = None):
        """Create holonomic constraint."""
        if not desired_pos:
            print("Warning: desired_pos not provided for holonomic constraint")
            return None
        
        # Create holonomic constraint for each contact frame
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
    
    def _create_frame_orientation_constraint(self, config: Dict, domain: Domain, 
                                             x0: np.ndarray, 
                                             desired_pos: Dict[str, np.ndarray] = None,
                                             reference: Dict = None):
        """Create frame orientation constraint."""
        # Get frame and desired orientation from config
        frame = config.get('frame')
        desired_ori = config.get('desired_ori')
        
        if not frame:
            print("Warning: frame not specified for frame_orientation constraint")
            return None
            
        if desired_ori is None:
            print("Warning: desired_ori not specified for frame_orientation constraint")
            return None
        
        return FrameOrientationConstraint(
            name=config['name'],
            robot=self.robot,
            frame=frame,
            index_key=domain.index_key,
            desired_ori=np.array(desired_ori)
        )
    
    def _create_contact_force_limit_constraint(self, config: Dict, domain: Domain, 
                                              x0: np.ndarray, 
                                              desired_pos: Dict[str, np.ndarray] = None,
                                              reference: Dict = None):
        """Create contact force limit constraint."""
        # Get contact frame from config
        contact_frame = config.get('contact_frame')
        if not contact_frame:
            print("Warning: contact_frame not specified for contact_force_limit constraint")
            return None
        
        # Use config bounds or defaults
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
    
    # Cost factory methods
    def _create_torque_cost(self, config: Dict, domain: Domain, x0: np.ndarray,
                            reference: Dict = None):
        """Create torque cost."""
        return TorqueCost(
            name=config['name'],
            weight=config.get('weight', 1.0),
            index_key=domain.index_key
        )
    
    def _create_velocity_cost(self, config: Dict, domain: Domain, 
                              x0: np.ndarray,
                              reference: Dict = None):
        """Create velocity cost."""
        return VelocityCost(
            name=config['name'],
            robot=self.robot,
            weight=config.get('weight', 1.0),
            index_key=domain.index_key
        )
    
    def _create_force_cost(self, config: Dict, domain: Domain, 
                           x0: np.ndarray,
                           reference: Dict = None):
        """Create force cost."""
        return ForceCost(
            name=config['name'],
            weight=config.get('weight', 1.0),
            frames=domain.contact_frames,
            index_key=domain.index_key
        )
    
    def _create_configuration_cost(self, config: Dict, domain: Domain, 
                                  x0: np.ndarray,
                                  reference: Dict = None):
        """Create configuration cost."""
        # Use reference configuration from config if available, otherwise use x0
        if reference and 'configuration' in reference:
            q_ref = np.array(reference['configuration'])
        else:
            # Fallback to x0 (position part only)
            q_ref = x0[:self.robot.nq]
        
        return ConfigurationCost(
            name=config['name'],
            weight=config.get('weight', 1.0),
            q_goal=q_ref,
            index_key=domain.index_key
        )


def create_hybrid_system_from_config_file(config_path: Union[str, Path], 
                                         robot: Robot, x0: np.ndarray, 
                                         desired_pos: Dict[str, np.ndarray] = None) -> HybridSystem:
    """Convenience function to create hybrid system from config file."""
    parser = ConfigParser(robot)
    config = parser.load_config(config_path)
    return parser.create_hybrid_system_from_config(config, x0, desired_pos) 