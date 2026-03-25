#!/usr/bin/env python3
"""Simple example of Bezier trajectory export and usage from YAML solution for mixed constraints."""

import os
import numpy as np
import matplotlib.pyplot as plt
import yaml
import argparse
import math
from src.g1_robot import G1Robot
from src.constraints.auxiliary.virtual_constraint import MixedVirtualConstraint
from src.hybrid_systems.config_parser import ConfigParser
from src.utils.math import matrix_to_rpy_numeric
import pinocchio as pin

def load_yaml_solution(yaml_path, domain_sequence):
    """Load solution data from YAML file (multi-domain support)."""
    with open(yaml_path, 'r') as file:
        all_data = yaml.safe_load(file)

    # Collect data from all domains in sequence
    all_solutions = {}
    total_time = 0

    for domain_name in domain_sequence:
        if domain_name not in all_data:
            raise ValueError(f"Domain '{domain_name}' not found in solution file. Available domains: {list(all_data.keys())}")

        data = all_data[domain_name]

        # Extract key data
        T = data['T'][0]  # Duration

        # Handle new nested bezier format (frames and joints)
        bezier_coeffs_dict = data.get('bezier_coeffs', {})
        if not isinstance(bezier_coeffs_dict, dict):
            raise ValueError(f"Expected bezier_coeffs to be a dictionary with 'frames' and 'joints' sections")

        # Infer spline order from the first coefficient array
        spline_order = None
        if 'frames' in bezier_coeffs_dict:
            for frame_name, frame_data in bezier_coeffs_dict['frames'].items():
                for axis_name, coeffs in frame_data.items():
                    spline_order = len(coeffs) - 1
                    break
                if spline_order is not None:
                    break
        if spline_order is None and 'joints' in bezier_coeffs_dict:
            for joint_name, coeffs in bezier_coeffs_dict['joints'].items():
                spline_order = len(coeffs) - 1
                break

        if spline_order is None:
            spline_order = 5  # Default fallback
        
        # Extract constraint specs (if available in solution file)
        constraint_specs = data.get('constraint_specs', [])

        # Extract trajectory data
        q_data = data['q']
        v_data = data['v']

        # Convert to numpy arrays
        num_nodes = len(q_data)
        
        # For G1 robot: 7 floating base + 21 actuated joints = 28 total
        floating_base_size = 7  # 3 pos + 4 quat for floating base
        vel_floating_base_size = 6  # 6 for floating base
        num_joints = 21  # G1 has 21 actuated joints
        
        q_traj = np.zeros((num_joints, num_nodes))
        v_traj = np.zeros((num_joints, num_nodes))
        
        # Extract only actuated joint data (skip floating base)
        for i in range(num_nodes):
            # Skip floating base, take only actuated joints
            start_idx = floating_base_size
            end_idx = floating_base_size + num_joints
            q_traj[:, i] = q_data[i][start_idx:end_idx]

            vel_start_idx = vel_floating_base_size
            vel_end_idx = vel_floating_base_size + num_joints
            v_traj[:, i] = v_data[i][vel_start_idx:vel_end_idx]
        
        # Create solution dictionary for this domain
        domain_solution = {
            'T': T,
            'bezier_coeffs': bezier_coeffs_dict,  # Store the nested dictionary
            'spline_order': spline_order,
            'constraint_specs': constraint_specs,  # Store constraint specs from solution
            'q_traj': q_traj,
            'v_traj': v_traj,
            'num_nodes': num_nodes,
            'num_joints': num_joints,
            'q_data': q_data,  # Keep full data for constraint evaluation
            'v_data': v_data,
            'start_time': total_time,
            'end_time': total_time + T,
            'ref_frame': data.get('ref_frame', ""),
            'ref_frame_domain': data.get('ref_frame_domain', ""),
            'reference_frame_type': data.get('reference_frame_type', ""),
        }

        all_solutions[domain_name] = domain_solution
        total_time += T

    return all_solutions, total_time


def extract_bezier_coeffs_for_constraint(bezier_coeffs_dict, constraint_spec, joint_names_to_idx=None):
    """
    Extract bezier coefficients for a specific constraint from the nested dictionary.

    Args:
        bezier_coeffs_dict: Dictionary with 'frames' and 'joints' sections
        constraint_spec: Constraint specification dict
        joint_names_to_idx: Optional mapping from joint names to indices

    Returns:
        List of coefficient arrays, one for each output of the constraint
    """
    coeffs_list = []

    if constraint_spec['type'] == 'joint':
        # Extract joint coefficients
        if 'joint_names' in constraint_spec:
            joint_names = constraint_spec['joint_names']
        elif 'indices' in constraint_spec and joint_names_to_idx is not None:
            # Reverse lookup from indices to names
            idx_to_names = {v: k for k, v in joint_names_to_idx.items()}
            joint_names = [idx_to_names[idx] for idx in constraint_spec['indices']]
        else:
            raise ValueError("Cannot determine joint names for constraint")

        joints_section = bezier_coeffs_dict.get('joints', {})
        for joint_name in joint_names:
            if joint_name not in joints_section:
                raise ValueError(f"Joint '{joint_name}' not found in bezier_coeffs")
            coeffs_list.append(np.array(joints_section[joint_name]))

    elif constraint_spec['type'] in ['ee_pos', 'ee_ori', 'com_pos']:
        # Extract frame-based coefficients
        frames_section = bezier_coeffs_dict.get('frames', {})

        if constraint_spec['type'] == 'com_pos':
            frame_name = 'com'
            axis_prefix = 'pos'
            default_axes = [0, 1, 2]
        elif constraint_spec['type'] == 'ee_ori':
            frame_name = constraint_spec['frame']
            axis_prefix = 'ori'
            default_axes = [0, 1, 2, 3]  # Quaternion has 4 components
        else:
            frame_name = constraint_spec['frame']
            axis_prefix = 'pos'
            default_axes = [0, 1, 2]

        if frame_name not in frames_section:
            raise ValueError(f"Frame '{frame_name}' not found in bezier_coeffs")

        frame_data = frames_section[frame_name]
        axes = constraint_spec.get('axes', default_axes)

        axis_names = ['x', 'y', 'z']
        if constraint_spec['type'] == 'ee_ori':
            axis_names = ['w', 'x', 'y', 'z',]

        for axis_idx in axes:
            axis_key = f"{axis_prefix}_{axis_names[axis_idx]}"
            if axis_key not in frame_data:
                raise ValueError(f"Axis '{axis_key}' not found for frame '{frame_name}'")
            coeffs_list.append(np.array(frame_data[axis_key]))

    else:
        raise ValueError(f"Unknown constraint type: {constraint_spec['type']}")

    return coeffs_list


def extract_velocity_bezier_coeffs_for_constraint(bezier_coeffs_dict, constraint_spec):
    """
    Extract velocity bezier coefficients for a specific constraint from the nested dictionary.

    Args:
        bezier_coeffs_dict: Dictionary with 'joint_vels' and 'frame_vels' sections
        constraint_spec: Constraint specification dict

    Returns:
        List of coefficient arrays, one for each output of the constraint, or None if not available
    """
    coeffs_list = []

    if constraint_spec['type'] == 'joint':
        # Extract joint velocity coefficients
        if 'joint_names' not in constraint_spec:
            return None

        joint_names = constraint_spec['joint_names']
        joint_vels_section = bezier_coeffs_dict.get('joint_vels', {})

        if not joint_vels_section:
            return None

        for joint_name in joint_names:
            if joint_name not in joint_vels_section:
                return None
            coeffs_list.append(np.array(joint_vels_section[joint_name]))

    elif constraint_spec['type'] in ['ee_pos', 'ee_ori', 'com_pos']:
        # Extract frame-based velocity coefficients
        frame_vels_section = bezier_coeffs_dict.get('frame_vels', {})

        if not frame_vels_section:
            return None

        if constraint_spec['type'] == 'com_pos':
            frame_name = 'com'
            axis_prefix = 'pos'
            default_axes = [0, 1, 2]
        elif constraint_spec['type'] == 'ee_ori':
            frame_name = constraint_spec['frame']
            axis_prefix = 'ori'
            # Angular velocity is 3D, even though orientation is 4D quaternion
            default_axes = [0, 1, 2]
        else:
            frame_name = constraint_spec['frame']
            axis_prefix = 'pos'
            default_axes = [0, 1, 2]

        if frame_name not in frame_vels_section:
            return None

        frame_data = frame_vels_section[frame_name]
        # For ee_ori, only use axes 0, 1, 2 (angular velocity is 3D)
        axes = constraint_spec.get('axes', default_axes)
        if constraint_spec['type'] == 'ee_ori':
            axes = [a for a in axes if a < 3]  # Filter out w component
        axis_names = ['x', 'y', 'z']

        for axis_idx in axes:
            axis_key = f"{axis_prefix}_{axis_names[axis_idx]}"
            if axis_key not in frame_data:
                return None
            coeffs_list.append(np.array(frame_data[axis_key]))

    else:
        return None

    return coeffs_list


def load_config_file(config_path):
    """Load configuration file to get mixed virtual constraint settings and domain sequence."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    # Get domain sequence from hybrid_system
    if 'hybrid_system' not in config or 'domain_sequence' not in config['hybrid_system']:
        raise ValueError("Config must contain 'hybrid_system.domain_sequence'")
    
    domain_sequence = config['hybrid_system']['domain_sequence']

    # Find mixed virtual constraint configurations for each domain
    mixed_constraint_configs = {}
    
    for domain_name in domain_sequence:
        mixed_constraint_config = None

        domain_config = {}
        for temp_dc in config['domains']:
            if domain_name == temp_dc['name']:
                domain_config = temp_dc
                continue

        for constraint in domain_config.get('constraints', []):
            if constraint.get('type') == 'mixed_virtual_constraint':
                mixed_constraint_config = constraint
                break
        
        if mixed_constraint_config:
            mixed_constraint_configs[domain_name] = mixed_constraint_config
        else:
            print(f"Warning: No mixed virtual constraint found for domain '{domain_name}'")

    if not mixed_constraint_configs:
        raise ValueError("No mixed virtual constraints found in any domain")

    return mixed_constraint_configs, domain_sequence


def create_mixed_virtual_constraint_from_config(robot, config_path):
    """Create mixed virtual constraint using configuration from config file."""
    # Load config
    mixed_constraint_configs, domain_sequence = load_config_file(config_path)
    
    # For now, use the first domain that has a mixed virtual constraint
    # TODO: Could be extended to handle different constraints per domain
    first_domain = next(iter(mixed_constraint_configs.keys()))
    mixed_constraint_config = mixed_constraint_configs[first_domain]
    
    # Extract parameters
    constraint_specs = mixed_constraint_config.get('constraint_specs', [])
    bezier_degree = mixed_constraint_config.get('bezier_degree', 5)
    enforce_velocity = mixed_constraint_config.get('enforce_velocity', True)
    frame = mixed_constraint_config.get('frame')
    ref_frame_type = mixed_constraint_config.get('reference_frame_type')
    frame_domain = mixed_constraint_config.get('frame_domain')
    current_domain_name = first_domain  # Use the domain name from the config

    # Process constraint specs to convert joint names to indices (same logic as registry)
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
                # Keep existing indices format
                pass
            else:
                print("Warning: Joint constraint must specify either 'joint_names' or 'indices'")
                continue
        
        processed_specs.append(processed_spec)
    
    # Calculate total number of constraints using processed specs
    n_constraints = 0
    for spec in processed_specs:
        if spec["type"] == "joint":
            n_constraints += len(spec["indices"])
        elif spec["type"] == "ee_ori":
            # Quaternion orientation has 4 components by default
            axes = spec.get("axes", [0, 1, 2, 3])
            n_constraints += len(axes)
        elif spec["type"] in ["ee_pos", "com_pos"]:
            axes = spec.get("axes", [0, 1, 2])
            n_constraints += len(axes)
    
    # Define index key for variables
    index_key = {
        "q": [0, 28],      # 7 floating base + 21 joints
        "v": [28, 55],     # 6 floating base + 21 joints  
        "bezier_coeffs": [1, n_constraints * (bezier_degree + 1) + 1],
        "T": [0, 1]        # Duration
    }
    
    return MixedVirtualConstraint(
        name=mixed_constraint_config.get('name', 'mixed_virtual_constraint'),
        robot=robot,
        index_key=index_key,
        constraint_specs=processed_specs,
        bezier_degree=bezier_degree,
        enforce_velocity=enforce_velocity,
        reference_frame_type=ref_frame_type,
        frame=frame,
        frame_domain=frame_domain,
        current_domain_name=current_domain_name,
    ), processed_specs, domain_sequence

def evaluate_mixed_constraints(robot, q_full, v_full, constraint_specs, ref_frame_pos=None):
    """Evaluate mixed constraint values from full robot state.

    Args:
        robot: Robot object
        q_full: Full configuration vector
        v_full: Full velocity vector
        constraint_specs: List of constraint specifications
        ref_frame_pos: Optional reference frame position to subtract from position constraints

    Returns:
        config_vals: Position constraint values
        vel_vals: Velocity constraint values
        constraint_names: Names for position constraints
        vel_constraint_names: Names for velocity constraints (may differ for orientation)
    """
    # Update robot state
    pin.framesForwardKinematics(robot.model, robot.data, q_full)
    pin.forwardKinematics(robot.model, robot.data, q_full, v_full)

    config_vals = []
    vel_vals = []
    constraint_names = []
    vel_constraint_names = []

    for spec in constraint_specs:
        if spec["type"] == "joint":
            # Joint constraints - handle both joint_names and indices formats
            if "joint_names" in spec:
                joint_names = spec["joint_names"]
                # Convert joint names to indices for extracting values
                joint_indices = []
                for jname in joint_names:
                    joint_id = robot.model.getJointId(jname)
                    joint_idx = joint_id - 2  # Skip world and root joints
                    joint_indices.append(joint_idx)
            else:
                joint_indices = spec["indices"]
                joint_names = [f"joint_{i}" for i in joint_indices]

            q_joints = q_full[robot.FLOATING_POS + np.array(joint_indices)]
            config_vals.extend(q_joints)
            constraint_names.extend(joint_names)

            # Velocities
            v_joints = v_full[robot.FLOATING_VEL + np.array(joint_indices)]
            vel_vals.extend(v_joints)
            vel_constraint_names.extend(joint_names)
            
        elif spec["type"] == "com_pos":
            # CoM position constraints
            axes = spec.get("axes", [0, 1, 2])
            pin.centerOfMass(robot.model, robot.data, q_full, v_full)
            com_pos = robot.data.com[0].copy()
            if ref_frame_pos is not None:
                com_pos = com_pos - ref_frame_pos
            config_vals.extend(com_pos[axes])
            constraint_names.extend([f"com_{['x', 'y', 'z'][i]}" for i in axes])

            # Velocities
            com_vel = robot.data.vcom[0][axes]
            vel_vals.extend(com_vel)
            vel_constraint_names.extend([f"com_{['x', 'y', 'z'][i]}" for i in axes])

        elif spec["type"] == "ee_pos":
            # End effector position constraints
            frame = spec["frame"]
            axes = spec.get("axes", [0, 1, 2])
            frame_id = robot.get_frame_id(frame)

            # Get frame position (relative to reference frame if provided)
            pos = robot.data.oMf[frame_id].translation.copy()
            if ref_frame_pos is not None:
                pos = pos - ref_frame_pos
            config_vals.extend(pos[axes])
            constraint_names.extend([
                f"{frame}_pos_{['x', 'y', 'z'][i]}" for i in axes
            ])

            # Velocities
            frame_vel = pin.getFrameVelocity(
                robot.model, robot.data, frame_id, pin.LOCAL_WORLD_ALIGNED #pin.LOCAL_WORLD_ALIGNED #pin.LOCAL_WORLD_ALIGNED #pin.WORLD #pin.LOCAL_WORLD_ALIGNED
            )
            vel = frame_vel.linear
            vel_vals.extend(vel[axes])
            vel_constraint_names.extend([
                f"{frame}_pos_{['x', 'y', 'z'][i]}" for i in axes
            ])

        elif spec["type"] == "ee_ori":
            # End effector orientation constraints (quaternion)
            frame = spec["frame"]
            axes = spec.get("axes", [0, 1, 2, 3])  # Default to all 4 quaternion components
            frame_id = robot.get_frame_id(frame)

            # Get frame orientation as quaternion
            ori = robot.data.oMf[frame_id].rotation
            quat = pin.Quaternion(ori).coeffs()  # [x, y, z, w]
            for ax in axes:
                if ax == 0:
                    config_vals.extend([quat[3]])
                else:
                    config_vals.extend([quat[ax - 1]])
            constraint_names.extend([
                f"{frame}_ori_{['w', 'x', 'y', 'z'][i]}" for i in axes
            ])

            # Angular velocity is 3D (no w component)
            frame_vel = pin.getFrameVelocity(
                robot.model, robot.data, frame_id, pin.WORLD
            )
            ang_vel = frame_vel.angular
            # Only use axes 0, 1, 2 for velocity (angular velocity is 3D)
            vel_axes = [a for a in axes if a < 3]
            vel_vals.extend(ang_vel[vel_axes])
            vel_constraint_names.extend([
                f"{frame}_ori_{['x', 'y', 'z'][i]}" for i in vel_axes
            ])
    
    return np.array(config_vals), np.array(vel_vals), constraint_names, vel_constraint_names


def plot_virtual_constraints(solution_path, config_path, output_dir='results', plot_name=None):
    """
    Plot virtual constraint trajectories with Bezier curve comparisons.

    Args:
        solution_path: Path to YAML solution file
        config_path: Path to config file containing mixed virtual constraint settings
        output_dir: Base output directory for plots (default: 'results')
        plot_name: Optional name for output plots. If None, derives from config path.

    Returns:
        Tuple of (position_plot_path, velocity_plot_path)
    """
    # Set matplotlib backend for headless environment
    import matplotlib
    matplotlib.use('Agg')

    # Setup robot
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
    mesh_dir = repo_root + "/rsc/g1"

    g1 = G1Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)

    # Parse the config
    config_parser = ConfigParser(g1)
    config_parser.load_config(config_path)

    # Load YAML solution
    if not os.path.exists(solution_path):
        raise FileNotFoundError(f"Solution file {solution_path} not found!")

    # Load config
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file {config_path} not found!")

    print("=== Loading Config ===")
    mixed_constraint, constraint_specs, domain_sequence = create_mixed_virtual_constraint_from_config(
        g1, config_path
    )

    print("=== Loading YAML Solution ===")
    all_solutions, total_time = load_yaml_solution(solution_path, domain_sequence)

    print(f"Total trajectory duration: {total_time:.3f}s")
    print(f"Domain sequence: {domain_sequence}")

    # Use solution file's constraint_specs for evaluation (has joint_names for labeling)
    first_domain = domain_sequence[0]
    solution_constraint_specs = all_solutions[first_domain].get('constraint_specs', constraint_specs)
    print(f"Mixed constraint specs: {solution_constraint_specs}")

    # Compute reference frame position for transforming position constraints
    ref_frame_pos = None
    reference_frame_type = all_solutions[first_domain].get('reference_frame_type', 'global')
    if reference_frame_type == 'body':
        ref_frame_name = all_solutions[first_domain].get('ref_frame')
        ref_frame_domain = all_solutions[first_domain].get('ref_frame_domain', first_domain)
        if ref_frame_name:
            # Get reference frame position at first node of the reference domain
            q0 = np.array(all_solutions[ref_frame_domain]['q_data'][0])
            pin.forwardKinematics(g1.model, g1.data, q0)
            pin.framesForwardKinematics(g1.model, g1.data, q0)
            ref_frame_id = g1.get_frame_id(ref_frame_name)
            ref_frame_pos = g1.data.oMf[ref_frame_id].translation.copy()
            print(f"Using reference frame '{ref_frame_name}' at position: {ref_frame_pos}")

    # Determine output naming
    if plot_name is not None:
        # Use provided plot name directly, output to output_dir
        output_subdir = output_dir
        file_prefix = plot_name
    else:
        # Derive from config path (original behavior)
        config_rel_path = os.path.relpath(config_path, 'configs')
        config_subfolder = os.path.dirname(config_rel_path)
        config_basename = os.path.basename(config_path)
        file_prefix = os.path.splitext(config_basename)[0]
        output_subdir = os.path.join(output_dir, config_subfolder) if config_subfolder else output_dir

    os.makedirs(output_subdir, exist_ok=True)

    # Concatenate all trajectory data across domains
    all_q_full_data = []
    all_v_full_data = []
    all_times = []
    current_time = 0

    # Get traj data from the domains
    for domain_name in domain_sequence:
        domain_solution = all_solutions[domain_name]
        T = domain_solution['T']
        num_nodes = domain_solution['num_nodes']
        
        # Create time array for this domain
        domain_times = np.linspace(current_time, current_time + T, num_nodes)
        all_times.extend(domain_times)
        
        # Add trajectory data
        for key in sorted(domain_solution['q_data'].keys()):
            all_q_full_data.append(domain_solution['q_data'][key])
            all_v_full_data.append(domain_solution['v_data'][key])
        
        current_time += T
    
    total_nodes = len(all_q_full_data)
    all_times = np.array(all_times)
    
    print(f"Total nodes across all domains: {total_nodes}")
    
    # Evaluate mixed constraints for each node across all domains
    print("\n=== Evaluating Mixed Constraints ===")
    mixed_constraint_traj = []
    mixed_constraint_vel_traj = []
    mixed_constraint_names = []
    mixed_vel_constraint_names = []

    # ------------------------- #
    # ------- Kinematics ------ #
    # ------------------------- #
    for i in range(total_nodes):
        q_full = np.array(all_q_full_data[i])
        v_full = np.array(all_v_full_data[i])

        config_vals, vel_vals, constraint_names, vel_constraint_names = evaluate_mixed_constraints(
            g1, q_full, v_full, solution_constraint_specs, ref_frame_pos
        )

        if i == 0:
            mixed_constraint_names = constraint_names
            mixed_vel_constraint_names = vel_constraint_names

        mixed_constraint_traj.append(config_vals)
        mixed_constraint_vel_traj.append(vel_vals)
    
    mixed_constraint_traj = np.array(mixed_constraint_traj).T  # [n_constraints, n_nodes]
    mixed_constraint_vel_traj = np.array(mixed_constraint_vel_traj).T

    # Note: Quaternion components don't need unwrapping (they're bounded [-1, 1])
    # Only unwrap if using legacy RPY representation (roll/pitch/yaw in name)
    # for j, name in enumerate(mixed_constraint_names):
    #     if '_ori_' in name and any(rpy in name for rpy in ['roll', 'pitch', 'yaw']):
    #         mixed_constraint_traj[j, :] = np.unwrap(mixed_constraint_traj[j, :])
    #         # Shift by nearest multiple of 2π to center around zero (based on mean)
    #         shift = np.round(np.mean(mixed_constraint_traj[j, :]) / (2 * np.pi)) * (2 * np.pi)
    #         mixed_constraint_traj[j, :] -= shift

    n_mixed_constraints = mixed_constraint_traj.shape[0]
    n_mixed_constraints_vel = mixed_constraint_vel_traj.shape[0]

    print(f"Number of mixed constraints: {n_mixed_constraints}")
    print(f"Number of mixed constraints vel: {n_mixed_constraints_vel}")
    print(f"Constraint names: {mixed_constraint_names}")
    print(f"Velocity constraint names: {mixed_vel_constraint_names}")
    
    # Create plots
    print("\n=== Creating Plots ===")
    
    # Colors will be automatically assigned by matplotlib for each domain
    
    # Configuration comparison plot for mixed constraints
    n_cols = min(4, n_mixed_constraints)
    n_rows = (n_mixed_constraints + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
    
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()

    # ------------------------- #
    # ----- Bezier Curves ----- #
    # ------------------------- #
    for j in range(n_mixed_constraints):
        ax = axes[j]
        ax.plot(
            all_times, mixed_constraint_traj[j, :], 'ko-',
            markersize=4, label='Original Trajectory', alpha=0.7
        )
        
        # Add vertical lines to show domain transitions
        current_time = 0
        for domain_name in domain_sequence[:-1]:  # Skip last domain to avoid line at end
            current_time += all_solutions[domain_name]['T']
            ax.axvline(x=current_time, color='r', linestyle='--', alpha=0.5)

        current_time = 0
        for domain_name in domain_sequence:
            domain_solution = all_solutions[domain_name]
            bezier_coeffs_dict = domain_solution['bezier_coeffs']
            spline_order = domain_solution['spline_order']

            # Extract bezier coefficients using solution file's constraint_specs
            # (these are the specs used when fitting, so they match the coefficients)
            solution_specs = all_solutions[domain_name].get('constraint_specs', [])
            all_constraint_coeffs = []
            for spec in solution_specs:
                coeffs = extract_bezier_coeffs_for_constraint(bezier_coeffs_dict, spec)
                all_constraint_coeffs.extend(coeffs)

            if len(all_constraint_coeffs) != n_mixed_constraints:
                print(f"Warning: Expected {n_mixed_constraints} constraints but found {len(all_constraint_coeffs)} coefficient arrays")

            # Evaluate Bezier curve at fine grid for this constraint
            domain_time = domain_solution['T']
            if j < len(all_constraint_coeffs):
                control_points = all_constraint_coeffs[j]
                t_fine = np.linspace(current_time, current_time + domain_time, 200)
                t_norm_fine = (t_fine - current_time) / domain_time
                bezier_values = []

                for t in t_norm_fine:
                    val = 0.0
                    for i, cp in enumerate(control_points):
                        binom = math.comb(spline_order, i)
                        val += cp * binom * (t**i) * ((1-t)**(spline_order-i))
                    bezier_values.append(val)

                ax.plot(t_fine, bezier_values, '-', label=domain_name)
            current_time += domain_solution['T']

        ax.set_title(f'{mixed_constraint_names[j]}')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for j in range(n_mixed_constraints, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    position_output_path = os.path.join(output_subdir, f'{file_prefix}_virtual_constraint_position.png')
    plt.savefig(position_output_path, dpi=300, bbox_inches='tight')
    print(f'Position plot saved to {position_output_path}')

    # Velocity comparison plot for mixed constraints
    n_cols_vel = min(4, n_mixed_constraints_vel)
    n_rows_vel = (n_mixed_constraints_vel + n_cols_vel - 1) // n_cols_vel
    fig_vel, axes_vel = plt.subplots(n_rows_vel, n_cols_vel, figsize=(15, 3*n_rows_vel))

    if n_rows_vel == 1:
        axes_vel = [axes_vel] if n_cols_vel == 1 else axes_vel
    else:
        axes_vel = axes_vel.flatten()

    # ------------------------- #
    # ----- Bezier Derivative - #
    # ------------------------- #
    for j in range(n_mixed_constraints_vel):
        ax = axes_vel[j]
        ax.plot(
            all_times, mixed_constraint_vel_traj[j, :], 'ko-',
            markersize=4, label='Original Velocity', alpha=0.7
        )

        # Add vertical lines to show domain transitions
        current_time = 0
        for domain_name in domain_sequence[:-1]:  # Skip last domain to avoid line at end
            current_time += all_solutions[domain_name]['T']
            ax.axvline(x=current_time, color='r', linestyle='--', alpha=0.5)

        current_time = 0
        for domain_name in domain_sequence:
            domain_solution = all_solutions[domain_name]
            bezier_coeffs_dict = domain_solution['bezier_coeffs']
            spline_order = domain_solution['spline_order']

            # Extract bezier coefficients using solution file's constraint_specs
            solution_specs = all_solutions[domain_name].get('constraint_specs', [])

            # Try to extract velocity coefficients first
            all_vel_coeffs = []
            all_pos_coeffs = []
            has_velocity_coeffs = True

            for spec in solution_specs:
                vel_coeffs = extract_velocity_bezier_coeffs_for_constraint(bezier_coeffs_dict, spec)
                pos_coeffs = extract_bezier_coeffs_for_constraint(bezier_coeffs_dict, spec)

                if vel_coeffs is not None:
                    all_vel_coeffs.extend(vel_coeffs)
                else:
                    has_velocity_coeffs = False

                all_pos_coeffs.extend(pos_coeffs)

            domain_time = domain_solution['T']
            t_fine = np.linspace(current_time, current_time + domain_time, 200)
            t_norm_fine = (t_fine - current_time) / domain_time

            if has_velocity_coeffs and j < len(all_vel_coeffs):
                # Use fitted velocity Bezier coefficients directly
                vel_control_points = all_vel_coeffs[j]
                bezier_values = []

                for t in t_norm_fine:
                    val = 0.0
                    for i, cp in enumerate(vel_control_points):
                        binom = math.comb(spline_order, i)
                        val += cp * binom * (t**i) * ((1-t)**(spline_order-i))
                    bezier_values.append(val)

                ax.plot(t_fine, bezier_values, '-', label=domain_name)
            elif j < len(all_pos_coeffs):
                # Fall back to derivative of position Bezier
                control_points = all_pos_coeffs[j]
                bezier_derivative_values = []

                # Compute derivative of Bezier curve
                # B'(t) = n * sum_{i=0}^{n-1} (P_{i+1} - P_i) * B_{i,n-1}(t)
                for t in t_norm_fine:
                    val = 0.0
                    for i in range(spline_order):  # 0 to n-1
                        delta_p = control_points[i+1] - control_points[i]
                        binom = math.comb(spline_order - 1, i)
                        val += delta_p * binom * (t**i) * ((1-t)**(spline_order-1-i))
                    # Scale by n/T for derivative w.r.t. real time
                    val *= spline_order / domain_time
                    bezier_derivative_values.append(val)

                ax.plot(t_fine, bezier_derivative_values, '-', label=f"{domain_name} (deriv)")

            current_time += domain_solution['T']

        ax.set_title(f'{mixed_vel_constraint_names[j]} Velocity')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Velocity')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for j in range(n_mixed_constraints_vel, len(axes_vel)):
        axes_vel[j].set_visible(False)

    plt.tight_layout()
    velocity_output_path = os.path.join(output_subdir, f'{file_prefix}_virtual_constraint_velocity.png')
    plt.savefig(velocity_output_path, dpi=300, bbox_inches='tight')
    print(f'Velocity plot saved to {velocity_output_path}')

    print("\n=== Analysis Complete ===")
    print(f"YAML solution loaded from: {solution_path}")
    print(f"Config loaded from: {config_path}")
    print(f"Plots saved to: {output_subdir}")

    return position_output_path, velocity_output_path


def main():
    """Main function with command line argument parsing."""
    parser = argparse.ArgumentParser(
        description='Load YAML solution and plot Bezier trajectories for mixed constraints'
    )
    parser.add_argument(
        '--solution-path',
        default='results/single_support_config_solution.yaml',
        help='Path to YAML solution file'
    )
    parser.add_argument(
        '--config-path',
        default='configs/single_support_config.yaml',
        help='Path to config file containing mixed virtual constraint settings'
    )
    parser.add_argument(
        '--output-dir',
        default='results',
        help='Output directory for plots'
    )

    args = parser.parse_args()

    position_path, velocity_path = plot_virtual_constraints(
        args.solution_path,
        args.config_path,
        args.output_dir
    )

    print(f"\nOutput files:")
    print(f"  Position: {position_path}")
    print(f"  Velocity: {velocity_path}")


if __name__ == "__main__":
    main() 