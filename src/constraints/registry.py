import numpy as np
import inspect
import functools
from typing import Dict, Callable

from .base import *
from .state import *
from .input import *
from .dynamics import *
from .auxiliary import *
from src.constraints.input.friction_cone import FrictionConeConstraint
from src.constraints.input.contact_force_limit import ContactForceLimitConstraint
from src.constraints.state.joint_limit import JointLimitConstraints
from src.constraints.state.com_position import CoMPositionConstraint
from src.constraints.input.zmp import ZMPConstraint
from src.constraints.dynamics.accelerations import JointAcceleration
from src.constraints.state.collision import CollisionConstraint
from src.constraints.state.frame_rate import FrameRateConstraint
from src.constraints.auxiliary.swing_traj import SwingTrajectoryConstraint
# Import all cost types
from src.cost import COST_FACTORY_MAP

# --- Generic Constraint Factory ---

def _create_generic_constraint(constraint_class: type, robot, config: Dict, 
                              domain, **kwargs):
    """Generic factory for creating constraints using introspection."""
    sig = inspect.signature(constraint_class.__init__)
    params = sig.parameters

    creation_kwargs = {}
    
    # A dictionary of arguments that can be passed directly from the calling context
    context_args = {
        'robot': robot,
        'domain': domain,
        'config': config,
        'name': config.get('name'),
        'index_key': domain.index_key,
        **kwargs
    }
    
    # A mapping from common YAML key names to their corresponding constructor parameter names
    alias_map = {
        'lb': 'lower_bound',
        'ub': 'upper_bound',
    }
    
    
    # Populate kwargs from the context and the config file
    for param_name, param in params.items():
        if param_name in ('self', 'kwargs', 'parameters'):
            continue
        
        # Prioritize arguments passed directly from the calling context
        if param_name in context_args:
            creation_kwargs[param_name] = context_args[param_name]
        # Check for the parameter name directly in the config
        elif param_name in config:
            value = config[param_name]
            # Convert lists to numpy arrays unless they are lists of strings
            if isinstance(value, list) and value and not isinstance(value[0], str):
                value = np.array(value)
            creation_kwargs[param_name] = value
        # Check for aliases in the config
        elif param_name in alias_map and alias_map[param_name] in config:
            value = config[alias_map[param_name]]
            if isinstance(value, list) and value and not isinstance(value[0], str):
                value = np.array(value)
            creation_kwargs[param_name] = value

    return constraint_class(**creation_kwargs)

# --- Specialized Constraint Factories ---

def _create_torque_limit_constraint(robot, config: Dict, domain, **kwargs):
    """Create torque limit constraint."""
    if hasattr(robot, 'torque_lims') and robot.torque_lims is not None:
        lb = -robot.torque_lims[robot.FLOATING_VEL:]
        ub = robot.torque_lims[robot.FLOATING_VEL:]
    else:
        bounds = domain.config_bounds.get('torque', {})
        lb = bounds.get('lower', -1.0) * np.ones(robot.nj_act)
        ub = bounds.get('upper', 1.0) * np.ones(robot.nj_act)
    
    return TorqueLimitConstraint(name=config['name'], lb=lb, ub=ub, index_key=domain.index_key)

def _create_velocity_limit_constraint(robot, config: Dict, domain, **kwargs):
    """Create velocity limit constraint."""
    bounds = domain.config_bounds.get('velocity', {})
    lb = bounds.get('lower', -1.0)
    ub = bounds.get('upper', 1.0)
    
    return VelocityLimitConstraint(
        name=config['name'], robot=robot, lb=lb * np.ones(robot.nj_act),
        ub=ub * np.ones(robot.nj_act), index_key=domain.index_key
    )

def _create_dynamics_constraint(robot, config: Dict, domain, **kwargs):
    """Create dynamics constraint."""
    return DynamicsConstraint(
        name=config['name'], robot=robot, index_key=domain.index_key,
        parameters={"nodes": domain.num_nodes, "contact_frames": domain.contact_frames}
    )

def _create_base_limit_constraint(robot, config: Dict, domain, **kwargs):
    """Create base limit constraint."""
    base_bounds = domain.config_bounds.get('base', {})
    lower_bound = np.array(base_bounds.get('lower', [-1.4, -1.0, -0.5]))
    upper_bound = np.array(base_bounds.get('upper', [-1.25, 1.0, 0.5]))
    
    return BaseLimitConstraints(
        name=config['name'], robot=robot, index_key=domain.index_key,
        lower_bound=lower_bound, upper_bound=upper_bound
    )

def _create_domain_time_constraint(robot, config: Dict, domain, **kwargs):
    """Create domain time constraint."""
    time_bounds = domain.config_bounds.get('domain_time', {})
    min_time = time_bounds.get('min_time', 0.5)
    max_time = time_bounds.get('max_time', 0.5)
    
    return DomainTimeConstraint(
        name=config['name'], min_time=min_time, max_time=max_time, index_key=domain.index_key
    )

def _create_friction_cone_constraint(robot, config: Dict, domain, **kwargs):
    """Create friction cone constraint."""
    friction_bounds = domain.config_bounds.get('friction_cone', {})
    mu = friction_bounds.get('mu', 0.5)
    gamma = friction_bounds.get('gamma', 0.5)

    return FrictionConeConstraint(
        name=config['name'], robot=robot, index_key=domain.index_key,
        parameters={"contact_frames": domain.contact_frames, "mu": mu, "gamma": gamma}
    )

def _create_holonomic_constraint(robot, config: Dict, domain, desired_pos, desired_ori, **kwargs):
    """Create holonomic constraint."""
    if not desired_pos:
        print("Warning: desired_pos not provided for holonomic constraint")
        return None

    relaxation = config['relaxation'] if 'relaxation' in config else 0.0

    constraints = []
    for frame in domain.contact_frames:
        if frame in desired_pos:
            constraint = HolonomicConstraint(
                name=f"{config['name']}_{frame}", robot=robot, frame=frame, relaxation=relaxation,
                index_key=domain.index_key, desired_pos=desired_pos[frame], desired_ori=desired_ori[frame]
            )
            constraints.append(constraint)
    
    return constraints

def _create_contact_force_limit_constraint(robot, config: Dict, domain, **kwargs):
    """Create contact force limit constraint."""
    contact_frame = config.get('contact_frame')
    if not contact_frame:
        print("Warning: contact_frame not specified for contact_force_limit constraint")
        return None
    
    force_bounds = domain.config_bounds.get('contact_force', {})
    lb = np.array(force_bounds.get('lower', [-100, -100, 0.0]))
    ub = np.array(force_bounds.get('upper', [100, 100, 1000]))
    
    return ContactForceLimitConstraint(
        name=config['name'], contact_frame=contact_frame, lb=lb, ub=ub, index_key=domain.index_key
    )

def _create_joint_limit_constraint(robot, config: Dict, domain, **kwargs):
    """Create joint limit constraint with optional custom modifications."""
    constraint = JointLimitConstraints(
        name=config['name'], robot=robot, index_key=domain.index_key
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
                if hasattr(robot, f'{group_name}_idx'):
                    joint_indices = getattr(robot, f'{group_name}_idx')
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

def _create_virtual_constraint(robot, config: Dict, domain, **kwargs):
    """Create virtual constraint for Bezier polynomial trajectory tracking."""
    from .auxiliary.virtual_constraint import JointVirtualConstraint
    
    bezier_degree = config.get('bezier_degree', 5)
    enforce_velocity = config.get('enforce_velocity', True)
    
    # Add parameters needed for the constraint
    parameters = {"nodes": domain.num_nodes}
    
    target_joints = config.get('target_joints', [])
    
    # Handle "all" case - use all actuated joints
    if target_joints == "all":
        target_joints = list(range(robot.nj_act))
    
    return JointVirtualConstraint(
        name=config['name'],
        robot=robot,
        index_key=domain.index_key,
        target_joints=target_joints,
        bezier_degree=bezier_degree,
        enforce_velocity=enforce_velocity,
        parameters=parameters
    )

def _create_mixed_virtual_constraint(robot, config: Dict, domain, **kwargs):
    """Create mixed virtual constraint for combined trajectory tracking."""
    from .auxiliary.virtual_constraint import MixedVirtualConstraint
    
    bezier_degree = config.get('bezier_degree', 5)
    enforce_velocity = config.get('enforce_velocity', True)
    stance_foot_frame = config.get('stance_foot_frame', 'right_foot_middle')
    
    # Add parameters needed for the constraint
    parameters = {"nodes": domain.num_nodes}
    
    # Get constraint specifications from config
    constraint_specs = config.get('constraint_specs', [])
    
    if not constraint_specs:
        print("Warning: No constraint_specs provided for mixed_virtual_constraint")
        return None
    
    # Convert joint names to indices if needed
    processed_specs = []
    for spec in constraint_specs:
        processed_spec = spec.copy()
        if spec["type"] == "joint":
            if "joint_names" in spec:
                # Convert joint names to indices
                joint_indices = []
                for joint_name in spec["joint_names"]:
                    try:
                        joint_id = robot.model.getJointId(joint_name)
                        # Convert to actuated joint index (skip floating base)
                        actuated_joint_idx = joint_id - 2  # Skip world and root joints
                        if 0 <= actuated_joint_idx < robot.nj_act:
                            joint_indices.append(actuated_joint_idx)
                        else:
                            print(f"Warning: Joint '{joint_name}' is not an actuated joint")
                    except Exception as e:
                        print(f"Warning: Could not find joint '{joint_name}': {e}")
                
                processed_spec["indices"] = joint_indices
                del processed_spec["joint_names"]  # Remove joint_names from processed spec
            elif "indices" in spec:
                # Keep existing indices format for backward compatibility
                pass
            else:
                print("Warning: Joint constraint must specify either 'joint_names' or 'indices'")
                continue
        
        processed_specs.append(processed_spec)
    
    return MixedVirtualConstraint(
        name=config['name'],
        robot=robot,
        index_key=domain.index_key,
        constraint_specs=processed_specs,
        stance_foot_frame=stance_foot_frame,
        bezier_degree=bezier_degree,
        enforce_velocity=enforce_velocity,
        parameters=parameters
    )

def _create_zmp_constraint(robot, config: Dict, domain, **kwargs):
    """Create ZMP constraint."""
    if 'foot_dimensions' not in config:
        print("Warning: foot_dimensions not specified for ZMP constraint")
        return None
    
    # Prepare parameters for ZMP constraint
    parameters = {
        "contact_frames": domain.contact_frames,
        "foot_dimensions": config['foot_dimensions']
    }
    
    return ZMPConstraint(
        name=config['name'],
        robot=robot,
        index_key=domain.index_key,
        parameters=parameters
    )

def _create_joint_acceleration_constraint(robot, config: Dict, domain, **kwargs):
    """Create joint acceleration constraint."""
    joint_idx = config.get('joint_idx')
    if joint_idx is None:
        print("Warning: joint_idx not specified for joint_acceleration constraint")
        return None
    
    if joint_idx == "all":
        joint_idx = list(range(robot.nj_act))
    
    # Get acceleration bounds from config or domain bounds
    acceleration_bounds = domain.config_bounds.get('acceleration', {})
    lb = config.get('lb', acceleration_bounds.get('lower', -10.0))
    ub = config.get('ub', acceleration_bounds.get('upper', 10.0))
    
    # Convert bounds to arrays if we have multiple joints
    if isinstance(joint_idx, list) and len(joint_idx) > 1:
        if isinstance(lb, (int, float)):
            lb = np.ones(len(joint_idx)) * lb
        if isinstance(ub, (int, float)):
            ub = np.ones(len(joint_idx)) * ub
    
    return JointAcceleration(
        name=config['name'],
        robot=robot,
        index_key=domain.index_key,
        joint_idx=joint_idx,
        lb=lb,
        ub=ub,
        parameters={"nodes": domain.num_nodes}
    )

def _create_collision_constraint(robot, config: Dict, domain, **kwargs):
    """Create collision constraint."""
    frames = config.get('frames', None)
    if frames is None:
        raise ValueError("Frames not specified for collision constraint!")

    if len(frames) != 2:
        raise ValueError("Must specify exactly two frames for the collision constraint!")

    radius = config.get('radius', None)
    if radius is None:
        raise ValueError("Radius not specified for collision constraint!")

    return CollisionConstraint(
        name=config['name'],
        robot=robot,
        index_key=domain.index_key,
        frames=frames,
        radius=radius,
    )


def _create_swing_trajectory_constraint(robot, config: Dict, domain, **kwargs):
    """Create swing trajectory constraint."""
    frame = config.get('frame')
    if frame is None:
        print("Warning: frame not specified for swing_trajectory constraint")
        return None
    
    # Get clearance parameters from config or domain bounds
    clearance_bounds = domain.config_bounds.get('swing_trajectory', {})
    min_clearance = config.get('min_clearance', 
                              clearance_bounds.get('min_clearance', 0.0))
    max_clearance = config.get('max_clearance', 
                              clearance_bounds.get('max_clearance', 0.075))
    peak_time = config.get('peak_time', 
                          clearance_bounds.get('peak_time', 0.75))
    
    # Prepare parameters for swing trajectory constraint
    parameters = {
        "num_nodes": domain.num_nodes,
        "min_clearance": min_clearance,
        "max_clearance": max_clearance,
        "peak_time": peak_time
    }
    
    # Set bounds for the constraint (clearance should be above desired trajectory)
    # The constraint is: clearance - desired_clearance >= 0
    # So we want the foot to be above the desired trajectory
    lb = np.array([0.0])  # Lower bound: clearance must be >= desired_clearance
    ub = np.array([0.1])  # No upper bound
    
    return SwingTrajectoryConstraint(
        name=config['name'],
        robot=robot,
        frame=frame,
        index_key=domain.index_key,
        parameters=parameters,
        lb=lb,
        ub=ub
    )


def _create_symmetric_config_constraint(robot, config: Dict, domain, **kwargs):
    """Create symmetric configuration constraint."""
    from .state.symmetric_config import SymmetricConfig
    
    relabel_matrix = config.get('relabel_matrix')
    if relabel_matrix is None:
        # Always get relabel matrix from robot if not provided
        relabel_matrix = robot.get_relabel_matrix()
    # Convert to numpy array if it's a list
    if isinstance(relabel_matrix, list):
        relabel_matrix = np.array(relabel_matrix)
    # Add parameters needed for the constraint
    parameters = {"nodes": domain.num_nodes}
    return SymmetricConfig(
        name=config['name'],
        robot=robot,
        index_key=domain.index_key,
        relabel_matrix=relabel_matrix,
        parameters=parameters
    )


# --- The Main Factory Map ---

# A map from constraint type names to their creation functions.
CONSTRAINT_FACTORY_MAP: Dict[str, Callable] = {
    "torque_limit": _create_torque_limit_constraint,
    "velocity_limit": _create_velocity_limit_constraint,
    "dynamics": _create_dynamics_constraint,
    "base_limit": _create_base_limit_constraint,
    "domain_time": _create_domain_time_constraint,
    "friction_cone": _create_friction_cone_constraint,
    "holonomic": _create_holonomic_constraint,
    "contact_force_limit": _create_contact_force_limit_constraint,
    "joint_limit": _create_joint_limit_constraint,
    "virtual_constraint": _create_virtual_constraint,
    "mixed_virtual_constraint": _create_mixed_virtual_constraint,
    "zmp": _create_zmp_constraint,
    "joint_acceleration": _create_joint_acceleration_constraint,
    "collision": _create_collision_constraint,
    "swing_trajectory": _create_swing_trajectory_constraint,
    "symmetric_config": _create_symmetric_config_constraint,
    # Constraints that can use the generic factory
    "fixed_state": functools.partial(_create_generic_constraint, constraint_class=FixedStateConstraint),
    "frame_orientation": functools.partial(_create_generic_constraint, constraint_class=FrameOrientationConstraint),
    "frame_position": functools.partial(_create_generic_constraint, constraint_class=FramePositionConstraint),
    "frame_rate": functools.partial(_create_generic_constraint, constraint_class=FrameRateConstraint),
    "step_length": functools.partial(_create_generic_constraint, constraint_class=StepLengthConstraint),
    "com_position": functools.partial(_create_generic_constraint, constraint_class=CoMPositionConstraint),
    "sigmoid_stair": functools.partial(_create_generic_constraint, constraint_class=SigmoidStairConstraint),
}