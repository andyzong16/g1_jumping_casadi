#!/usr/bin/env python3
"""Fit Bezier curves to trajectory data and add virtual constraint coefficients to solution.

This script takes a config YAML path, auto-discovers the newest timestamped results
directory, finds all solution YAML files within it, fits Bezier polynomials to the
specified joints/frames, and outputs the bezier coefficients.

Usage:
    # Auto-discover newest run from config path (processes all solutions in folder)
    python fit_virtual_constraints.py --config configs/walking/forward_walking_config.yaml

    # Use a specific timestamped run folder
    python fit_virtual_constraints.py --config configs/walking/forward_walking_config.yaml --run 2026-02-18_14-30-00_forward_walking_config
"""

import os
import argparse
import yaml
import numpy as np
import pinocchio as pin
import glob
from pathlib import Path
from src.utils.math import matrix_to_rpy_numeric

from src.g1_robot import G1Robot
from virtual_constraint_plotter import plot_virtual_constraints


def find_results_dir(config_path, run=None):
    """Find the results directory for a given config path.

    Derives the results folder from the config path structure, matching the
    convention used by g1_config_example.py. If no run is specified, returns
    the newest timestamped subdirectory.

    Args:
        config_path: Path to the config YAML file.
        run: Optional specific timestamped run folder name.

    Returns:
        Path to the results directory.

    Raises:
        FileNotFoundError: If no results directory or runs are found.
    """
    config_dir = os.path.dirname(config_path)
    config_folder = os.path.basename(config_dir) if config_dir and config_dir != "configs" else None

    if config_folder:
        base_results_dir = os.path.join("results", config_folder)
    else:
        base_results_dir = "results"

    if not os.path.isdir(base_results_dir):
        raise FileNotFoundError(f"Results directory not found: {base_results_dir}")

    if run:
        run_dir = os.path.join(base_results_dir, run)
        if not os.path.isdir(run_dir):
            raise FileNotFoundError(f"Specified run directory not found: {run_dir}")
        return run_dir

    # List subdirectories and sort lexicographically (timestamp prefix ensures newest is last)
    subdirs = [
        d for d in os.listdir(base_results_dir)
        if os.path.isdir(os.path.join(base_results_dir, d))
    ]
    if not subdirs:
        raise FileNotFoundError(f"No run directories found in: {base_results_dir}")

    subdirs.sort()
    newest = subdirs[-1]
    return os.path.join(base_results_dir, newest)


def load_yaml(filepath):
    """Load a YAML file."""
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)


def save_yaml(data, filepath):
    """Save data to a YAML file with proper formatting."""
    class BlockList(list):
        pass

    # Convert constraint_specs to BlockList for proper formatting
    for domain_name, domain_data in data.items():
        if isinstance(domain_data, dict) and 'constraint_specs' in domain_data:
            domain_data['constraint_specs'] = BlockList(domain_data['constraint_specs'])

    class InlineDumper(yaml.SafeDumper):
        def represent_regular_list(self, data):
            if isinstance(data, BlockList):
                return self.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=False)
            return self.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)

    InlineDumper.add_representer(list, InlineDumper.represent_regular_list)
    InlineDumper.add_representer(BlockList, InlineDumper.represent_regular_list)

    with open(filepath, 'w') as f:
        yaml.dump(data, f, Dumper=InlineDumper, default_flow_style=None, sort_keys=False)


def bernstein_poly(i, n, t):
    """Compute Bernstein polynomial B_i^n(t) for array of t values."""
    from scipy.special import comb
    return comb(n, i) * (t ** i) * ((1 - t) ** (n - i))


def evaluate_bezier(coeffs, t):
    """Evaluate Bezier polynomial at normalized time t."""
    n = len(coeffs) - 1
    result = np.zeros_like(t)
    for i in range(n + 1):
        result += coeffs[i] * bernstein_poly(i, n, t)
    return result


def fit_bezier_curve(trajectory_data, degree=5):
    """Fit a Bezier curve to trajectory data using least squares.

    Args:
        trajectory_data: Array of values at each time point (shape: [num_nodes])
        degree: Degree of the Bezier polynomial

    Returns:
        Array of Bezier coefficients (shape: [degree+1])
    """
    num_nodes = len(trajectory_data)
    # Normalized time values
    t_normalized = np.linspace(0, 1, num_nodes)

    # Build the design matrix (Bernstein basis evaluated at each time)
    A = np.zeros((num_nodes, degree + 1))
    for i in range(degree + 1):
        A[:, i] = bernstein_poly(i, degree, t_normalized)

    # Solve least squares problem: A @ coeffs = trajectory_data
    coeffs, residuals, rank, s = np.linalg.lstsq(A, trajectory_data, rcond=None)

    return coeffs


def extract_joint_trajectory(solution_domain, joint_idx, robot):
    """Extract trajectory for a specific joint from solution data.

    Args:
        solution_domain: Solution data for a specific domain
        joint_idx: Index of the joint (actuated joint index, 0-indexed)
        robot: Robot object

    Returns:
        Array of joint positions at each node
    """
    q_data = solution_domain['q']
    num_nodes = len(q_data)

    # Convert to absolute joint index (add floating base offset)
    abs_joint_idx = robot.FLOATING_POS + joint_idx

    trajectory = []
    for node in range(num_nodes):
        trajectory.append(q_data[node][abs_joint_idx])

    return np.array(trajectory)


def extract_frame_trajectory(solution_domain, robot, frame_name, trajectory_type, axis):
    """Extract trajectory for a specific frame from solution data.

    Args:
        solution_domain: Solution data for a specific domain
        robot: Robot object
        frame_name: Name of the frame
        trajectory_type: Type of trajectory ("pos" or "ori")
        axis: Axis index (0=x, 1=y, 2=z)

    Returns:
        Array of frame position/orientation values at each node
    """
    q_data = solution_domain['q']
    num_nodes = len(q_data)
    frame_id = robot.get_frame_id(frame_name)

    trajectory = []
    for node in range(num_nodes):
        q = np.array(q_data[node])
        pin.forwardKinematics(robot.model, robot.data, q)
        pin.framesForwardKinematics(robot.model, robot.data, q)

        if trajectory_type == "pos":
            value = robot.data.oMf[frame_id].translation[axis]
        elif trajectory_type == "ori":
            rotation_matrix = robot.data.oMf[frame_id].rotation
            quat = pin.Quaternion(rotation_matrix)
            # coeffs() returns [x, y, z, w]
            if axis == 0:
                value = quat.coeffs()[3]
            else:
                value = quat.coeffs()[axis - 1]
        else:
            raise ValueError(f"Unknown trajectory type: {trajectory_type}")

        trajectory.append(value)

    return np.array(trajectory)


def extract_com_trajectory(solution_domain, robot, axis):
    """Extract CoM trajectory from solution data.

    Args:
        solution_domain: Solution data for a specific domain
        robot: Robot object
        axis: Axis index (0=x, 1=y, 2=z)

    Returns:
        Array of CoM position values at each node
    """
    q_data = solution_domain['q']
    num_nodes = len(q_data)

    trajectory = []
    for node in range(num_nodes):
        q = np.array(q_data[node])
        pin.forwardKinematics(robot.model, robot.data, q)
        com = pin.centerOfMass(robot.model, robot.data, q)
        trajectory.append(com[axis])

    return np.array(trajectory)


def extract_joint_velocity_trajectory(solution_domain, joint_idx, robot):
    """Extract velocity trajectory for a specific joint from solution data.

    Args:
        solution_domain: Solution data for a specific domain
        joint_idx: Index of the joint (actuated joint index, 0-indexed)
        robot: Robot object

    Returns:
        Array of joint velocities at each node
    """
    v_data = solution_domain['v']
    num_nodes = len(v_data)

    # Convert to absolute velocity index (add floating base offset)
    abs_vel_idx = robot.FLOATING_VEL + joint_idx

    trajectory = []
    for node in range(num_nodes):
        trajectory.append(v_data[node][abs_vel_idx])

    return np.array(trajectory)


def extract_frame_velocity_trajectory(solution_domain, robot, frame_name, trajectory_type, axis):
    """Extract velocity trajectory for a specific frame from solution data.

    Args:
        solution_domain: Solution data for a specific domain
        robot: Robot object
        frame_name: Name of the frame
        trajectory_type: Type of trajectory ("pos" or "ori")
        axis: Axis index (0=x, 1=y, 2=z)

    Returns:
        Array of frame velocity values at each node
    """
    q_data = solution_domain['q']
    v_data = solution_domain['v']
    num_nodes = len(q_data)
    frame_id = robot.get_frame_id(frame_name)

    trajectory = []
    for node in range(num_nodes):
        q = np.array(q_data[node])
        v = np.array(v_data[node])
        pin.forwardKinematics(robot.model, robot.data, q, v)
        pin.framesForwardKinematics(robot.model, robot.data, q)

        if trajectory_type == "pos":
            frame_vel = pin.getFrameVelocity(
                robot.model, robot.data, frame_id, pin.LOCAL_WORLD_ALIGNED #pin.WORLD #LOCAL_WORLD_ALIGNED
            )
            value = frame_vel.linear[axis]
        elif trajectory_type == "ori":
            frame_vel = pin.getFrameVelocity(
                robot.model, robot.data, frame_id, pin.WORLD #pin.LOCAL
            )
            value = frame_vel.angular[axis]
        else:
            raise ValueError(f"Unknown trajectory type: {trajectory_type}")

        trajectory.append(value)

    return np.array(trajectory)


def extract_com_velocity_trajectory(solution_domain, robot, axis):
    """Extract CoM velocity trajectory from solution data.

    Args:
        solution_domain: Solution data for a specific domain
        robot: Robot object
        axis: Axis index (0=x, 1=y, 2=z)

    Returns:
        Array of CoM velocity values at each node
    """
    q_data = solution_domain['q']
    v_data = solution_domain['v']
    num_nodes = len(q_data)

    trajectory = []
    for node in range(num_nodes):
        q = np.array(q_data[node])
        v = np.array(v_data[node])
        pin.forwardKinematics(robot.model, robot.data, q, v)
        pin.centerOfMass(robot.model, robot.data, q, v)
        trajectory.append(robot.data.vcom[0][axis])

    return np.array(trajectory)


def get_joint_name_from_index(robot, joint_idx):
    """Get joint name from actuated joint index.

    Args:
        robot: Robot object
        joint_idx: Actuated joint index (0-indexed)

    Returns:
        Joint name string
    """
    # Add offset for floating base (skip world and root joints)
    abs_joint_id = joint_idx + 2
    if abs_joint_id < len(robot.model.names):
        return robot.model.names[abs_joint_id]
    return f"joint_{joint_idx}"


def parse_virtual_constraints(config):
    """Parse virtual constraint specifications from config.

    Returns:
        Dictionary mapping domain names to list of virtual constraint specs
    """
    domain_constraints = {}

    for domain_config in config.get('domains', []):
        domain_name = domain_config.get('name')
        constraints = domain_config.get('constraints', [])

        for constraint in constraints:
            if constraint.get('type') in ['mixed_virtual_constraint', 'virtual_constraint']:
                if constraint.get('enabled', True):
                    if domain_name not in domain_constraints:
                        domain_constraints[domain_name] = []
                    domain_constraints[domain_name].append(constraint)

    return domain_constraints


def fit_virtual_constraints(solution_path, config_path, output_path=None, plot=False, plot_output_dir=None):
    """Main function to fit virtual constraints to solution data.

    Args:
        solution_path: Path to solution YAML file
        config_path: Path to config YAML file
        output_path: Path for output YAML file (default: adds _fitted suffix)
        plot: Whether to plot the fitted curves
        plot_output_dir: Directory for plot output (default: uses config-based directory)
    """
    # Load solution and config
    print(f"Loading solution from {solution_path}")
    solution = load_yaml(solution_path)

    print(f"Loading config from {config_path}")
    config = load_yaml(config_path)

    # Initialize robot
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
    mesh_dir = repo_root + "/rsc/g1"
    robot = G1Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)

    # Parse virtual constraints from config
    domain_constraints = parse_virtual_constraints(config)

    if not domain_constraints:
        print("No virtual constraints found in config file")
        return

    print(f"\nFound virtual constraints in domains: {list(domain_constraints.keys())}")

    # Process each domain
    for domain_name, constraints in domain_constraints.items():
        if domain_name not in solution:
            print(f"Warning: Domain '{domain_name}' not found in solution")
            continue

        print(f"\nProcessing domain: {domain_name}")
        solution_domain = solution[domain_name]

        for constraint in constraints:
            constraint_name = constraint.get('name', 'unnamed')
            print(f"  Fitting constraint: {constraint_name}")

            # Get constraint specifications
            constraint_specs = constraint.get('constraint_specs', [])
            if not constraint_specs:
                print(f"    No constraint_specs found, skipping")
                continue

            bezier_degree = constraint.get('bezier_degree', 5)

            # Get reference frame info for position transformations
            reference_frame_type = constraint.get('reference_frame_type', 'global')
            ref_frame_name = constraint.get('frame', 'origin')
            ref_frame_domain = constraint.get('frame_domain', domain_name)

            # Calculate reference frame position if using body frame
            ref_frame_pos = np.zeros(3)
            # TODO: Consider making this use the position at every node rather than just the first, like how it is in the optimization
            if reference_frame_type == 'body' and ref_frame_domain == domain_name:
                # Use the reference frame position at the first node
                q0 = np.array(solution_domain['q'][0])
                pin.forwardKinematics(robot.model, robot.data, q0)
                pin.framesForwardKinematics(robot.model, robot.data, q0)
                ref_frame_id = robot.get_frame_id(ref_frame_name)
                ref_frame_pos = robot.data.oMf[ref_frame_id].translation.copy()
                print(f"    Using reference frame '{ref_frame_name}' at position: {ref_frame_pos}")
            elif reference_frame_type == 'body' and ref_frame_domain != domain_name:
                # Use the reference frame position from the start of the specified domain
                if ref_frame_domain not in solution:
                    raise ValueError(f"Reference frame domain '{ref_frame_domain}' not found in solution")
                q0 = np.array(solution[ref_frame_domain]['q'][0])
                pin.forwardKinematics(robot.model, robot.data, q0)
                pin.framesForwardKinematics(robot.model, robot.data, q0)
                ref_frame_id = robot.get_frame_id(ref_frame_name)
                ref_frame_pos = robot.data.oMf[ref_frame_id].translation.copy()
                print(f"    Using reference frame '{ref_frame_name}' from domain '{ref_frame_domain}' at position: {ref_frame_pos}")

            # Initialize bezier coefficients storage
            bezier_coeffs_dict = {"joints": {}, "frames": {}, "joint_vels": {}, "frame_vels": {}}

            # Process each constraint spec
            for spec in constraint_specs:
                spec_type = spec.get('type')

                if spec_type == 'joint':
                    # Fit Bezier curves to joint trajectories
                    # Handle both 'indices' and 'joint_names' formats
                    joint_data = []
                    if 'indices' in spec:
                        for idx in spec['indices']:
                            joint_idx = int(idx)
                            joint_name = get_joint_name_from_index(robot, joint_idx)
                            joint_data.append((joint_idx, joint_name))
                    elif 'joint_names' in spec:
                        for jname in spec['joint_names']:
                            try:
                                joint_id = robot.model.getJointId(jname)
                                # Convert to actuated joint index (skip world and root joints)
                                joint_idx = joint_id - 2
                                if 0 <= joint_idx < robot.nj_act:
                                    joint_data.append((joint_idx, jname))
                                else:
                                    print(f"    Warning: Joint '{jname}' is not an actuated joint")
                            except Exception as e:
                                print(f"    Warning: Could not find joint '{jname}': {e}")

                    for joint_idx, joint_name in joint_data:
                        # Extract position trajectory
                        trajectory = extract_joint_trajectory(solution_domain, joint_idx, robot)

                        # Fit Bezier curve for position
                        coeffs = fit_bezier_curve(trajectory, degree=bezier_degree)

                        # Store position coefficients
                        bezier_coeffs_dict["joints"][joint_name] = coeffs.tolist()

                        # Extract velocity trajectory
                        vel_trajectory = extract_joint_velocity_trajectory(solution_domain, joint_idx, robot)

                        # Fit Bezier curve for velocity
                        vel_coeffs = fit_bezier_curve(vel_trajectory, degree=bezier_degree)

                        # Store velocity coefficients
                        bezier_coeffs_dict["joint_vels"][joint_name] = vel_coeffs.tolist()
                        print(f"    Fitted joint: {joint_name} (pos + vel)")

                elif spec_type in ['ee_pos', 'ee_ori']:
                    # Fit Bezier curves to end effector trajectories
                    frame = spec.get('frame')
                    # Orientation uses 4 quaternion components, position uses 3 axes
                    default_axes = [0, 1, 2, 3] if spec_type == "ee_ori" else [0, 1, 2]
                    axes = spec.get('axes', default_axes)

                    if frame not in bezier_coeffs_dict["frames"]:
                        bezier_coeffs_dict["frames"][frame] = {}
                    if frame not in bezier_coeffs_dict["frame_vels"]:
                        bezier_coeffs_dict["frame_vels"][frame] = {}

                    trajectory_type = "pos" if spec_type == "ee_pos" else "ori"
                    type_suffix = trajectory_type
                    axis_names = {0: "x", 1: "y", 2: "z"}
                    quat_axis_names = {0: "w", 1: "x", 2: "y", 3: "z"}

                    for axis in axes:
                        # Extract position trajectory
                        trajectory = extract_frame_trajectory(
                            solution_domain, robot, frame, trajectory_type, axis
                        )

                        # Transform position trajectories into reference frame
                        if spec_type == "ee_pos" and reference_frame_type == 'body':
                            # TODO: Consider only offsetting x-y and keeping z relative to the ground, not the ankle link
                            #   This makes it difficult for multi-height terrain, but you can always set the height in th RL, tbd.
                            trajectory = trajectory - ref_frame_pos[axis]

                        # Fit Bezier curve for position
                        coeffs = fit_bezier_curve(trajectory, degree=bezier_degree)

                        # Store position coefficients
                        if "ee_ori" in spec_type:
                            quat_axis_name = f"{type_suffix}_{quat_axis_names[axis]}"
                            bezier_coeffs_dict["frames"][frame][quat_axis_name] = coeffs.tolist()
                            print(f"    Fitted {frame} {quat_axis_name} (ori)")
                        else:
                            axis_name = f"{type_suffix}_{axis_names[axis]}"
                            bezier_coeffs_dict["frames"][frame][axis_name] = coeffs.tolist()
                            print(f"    Fitted {frame} {axis_name} (pos)")

                        # For orientation, angular velocity is 3D (no w component)
                        # For position, velocity matches all 3 axes
                        if spec_type == "ee_ori" and quat_axis_names[axis] == 'w':
                            # Skip velocity fitting for quaternion w component
                            continue

                        # Extract velocity trajectory
                        vel_axis = axis
                        if "ee_ori" in spec_type:
                            vel_axis -= 1
                        vel_trajectory = extract_frame_velocity_trajectory(
                            solution_domain, robot, frame, trajectory_type, vel_axis
                        )

                        # Fit Bezier curve for velocity
                        vel_coeffs = fit_bezier_curve(vel_trajectory, degree=bezier_degree)

                        # Store velocity coefficients
                        if "ee_ori" in spec_type:
                            quat_axis_name = f"{type_suffix}_{quat_axis_names[axis]}"
                            bezier_coeffs_dict["frame_vels"][frame][quat_axis_name] = vel_coeffs.tolist()
                            print(f"    Fitted {frame} {quat_axis_name} (vel)")
                        else:
                            axis_name = f"{type_suffix}_{axis_names[vel_axis]}"
                            bezier_coeffs_dict["frame_vels"][frame][axis_name] = vel_coeffs.tolist()
                            print(f"    Fitted {frame} {axis_name} (vel)")

                elif spec_type == 'com_pos':
                    # Fit Bezier curves to CoM trajectory
                    axes = spec.get('axes', [0, 1, 2])
                    frame = "com"

                    if frame not in bezier_coeffs_dict["frames"]:
                        bezier_coeffs_dict["frames"][frame] = {}
                    if frame not in bezier_coeffs_dict["frame_vels"]:
                        bezier_coeffs_dict["frame_vels"][frame] = {}

                    axis_names = {0: "x", 1: "y", 2: "z"}

                    for axis in axes:
                        # Extract position trajectory
                        trajectory = extract_com_trajectory(solution_domain, robot, axis)

                        # Transform CoM trajectories into reference frame
                        if reference_frame_type == 'body':
                            trajectory = trajectory - ref_frame_pos[axis]

                        # Fit Bezier curve for position
                        coeffs = fit_bezier_curve(trajectory, degree=bezier_degree)

                        # Store position coefficients
                        axis_name = f"pos_{axis_names[axis]}"
                        bezier_coeffs_dict["frames"][frame][axis_name] = coeffs.tolist()

                        # Extract velocity trajectory
                        vel_trajectory = extract_com_velocity_trajectory(solution_domain, robot, axis)

                        # Fit Bezier curve for velocity
                        vel_coeffs = fit_bezier_curve(vel_trajectory, degree=bezier_degree)

                        # Store velocity coefficients
                        bezier_coeffs_dict["frame_vels"][frame][axis_name] = vel_coeffs.tolist()
                        print(f"    Fitted CoM {axis_name} (pos + vel)")

            # Add bezier coefficients to solution
            solution[domain_name]['bezier_coeffs'] = bezier_coeffs_dict

            # Add metadata if not present
            if 'spline_order' not in solution[domain_name]:
                solution[domain_name]['spline_order'] = bezier_degree

            # Always update constraint_specs to reflect actual axes used for fitting
            updated_specs = []
            for spec in constraint_specs:
                updated_spec = spec.copy()
                if spec.get('type') == 'ee_ori':
                    # Quaternion orientation uses 4 components
                    updated_spec['axes'] = [0, 1, 2, 3]
                updated_specs.append(updated_spec)
            solution[domain_name]['constraint_specs'] = updated_specs

            # Add reference frame metadata to match optimizer output
            if 'ref_frame' not in solution[domain_name]:
                solution[domain_name]['ref_frame'] = ref_frame_name
            if 'ref_frame_domain' not in solution[domain_name]:
                solution[domain_name]['ref_frame_domain'] = ref_frame_domain
            if 'reference_frame_type' not in solution[domain_name]:
                solution[domain_name]['reference_frame_type'] = reference_frame_type

    # Save output
    if output_path is None:
        # Default: overwrite the original solution file
        output_path = solution_path

    print(f"\nSaving fitted solution to {output_path}")
    save_yaml(solution, output_path)

    print("\nFitting complete!")

    # Plot if requested
    if plot:
        print("\nGenerating plots...")
        try:
            # Derive plot name from solution filename
            solution_basename = os.path.basename(solution_path)
            plot_name = os.path.splitext(solution_basename)[0]

            # Use provided output dir or default
            if plot_output_dir is not None:
                position_path, velocity_path = plot_virtual_constraints(
                    str(output_path), config_path, output_dir=plot_output_dir, plot_name=plot_name
                )
            else:
                position_path, velocity_path = plot_virtual_constraints(
                    str(output_path), config_path
                )
            print(f"Position plot: {position_path}")
            print(f"Velocity plot: {velocity_path}")
        except Exception as e:
            print(f"Warning: Could not generate plots: {e}")
            print(f"You can plot manually with: python virtual_constraint_plotter.py --solution-path {output_path} --config-path {config_path}")


def fit_gait_library(gait_lib_dir, config_path, in_place=False, plot=False):
    """Fit virtual constraints to all solutions in a gait library directory.

    Args:
        gait_lib_dir: Path to directory containing solution YAML files
        config_path: Path to config YAML file (used for all solutions)
        in_place: If True, overwrite original files; if False, create _fitted.yaml files
        plot: Whether to plot the fitted curves
    """
    # Find all solution files (exclude _fitted and _nlp_export files)
    pattern = os.path.join(gait_lib_dir, '*_solution_*.yaml')
    solution_files = sorted(glob.glob(pattern))
    solution_files = [f for f in solution_files if '_fitted' not in f]

    if not solution_files:
        print(f"No solution files found in {gait_lib_dir}")
        print(f"Looked for pattern: {pattern}")
        return

    print(f"Found {len(solution_files)} solution files to process")
    print(f"Using config: {config_path}")
    print(f"Mode: {'in-place (overwriting originals)' if in_place else 'creating _fitted.yaml files'}")

    # Create plots subfolder if plotting
    plots_dir = None
    if plot:
        plots_dir = os.path.join(gait_lib_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        print(f"Plots will be saved to: {plots_dir}")

    for i, solution_file in enumerate(solution_files):
        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(solution_files)}] Processing: {os.path.basename(solution_file)}")
        print('='*60)

        # Determine output path
        if in_place:
            output_path = solution_file
        else:
            solution_path_obj = Path(solution_file)
            output_path = solution_path_obj.parent / f"{solution_path_obj.stem}_fitted.yaml"

        # Process this solution (will raise on error, causing exit)
        fit_virtual_constraints(
            solution_file,
            config_path,
            output_path=str(output_path),
            plot=plot,
            plot_output_dir=plots_dir
        )

    print(f"\n{'='*60}")
    print(f"Gait library fitting complete! Processed {len(solution_files)} files.")
    print('='*60)


def main():
    parser = argparse.ArgumentParser(
        description="Fit Bezier curves to trajectory data and add virtual constraint coefficients",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-discover newest run and fit all solutions
  python fit_virtual_constraints.py --config configs/walking/forward_walking_config.yaml

  # Fit and plot results
  python fit_virtual_constraints.py --config configs/walking/forward_walking_config.yaml --plot

  # Use a specific timestamped run
  python fit_virtual_constraints.py --config configs/walking/forward_walking_config.yaml --run 2026-02-18_14-30-00_forward_walking_config
        """
    )

    parser.add_argument(
        '--config',
        required=True,
        help='Path to config YAML file'
    )

    parser.add_argument(
        '--run',
        help='Specific timestamped run folder name (default: newest run)'
    )

    parser.add_argument(
        '--plot', '-p',
        action='store_true',
        help='Generate plots of fitted curves'
    )

    args = parser.parse_args()

    # Find the results directory from the config path
    results_dir = find_results_dir(args.config, run=args.run)
    print(f"Using results directory: {results_dir}")

    # Find all solution YAML files (exclude _fitted and _nlp_export files)
    all_yamls = sorted(glob.glob(os.path.join(results_dir, '*solution*.yaml')))
    solution_files = [
        f for f in all_yamls
        if '_fitted' not in f and '_nlp_export' not in f
    ]

    if not solution_files:
        print(f"No solution files found in {results_dir}")
        return

    print(f"Found {len(solution_files)} solution file(s) to process")
    print(f"Using config: {args.config}")

    # Create plots subfolder if plotting
    plots_dir = None
    if args.plot:
        plots_dir = os.path.join(results_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        print(f"Plots will be saved to: {plots_dir}")

    for i, solution_file in enumerate(solution_files):
        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(solution_files)}] Processing: {os.path.basename(solution_file)}")
        print('='*60)

        fit_virtual_constraints(
            solution_file,
            args.config,
            plot=args.plot,
            plot_output_dir=plots_dir
        )

    print(f"\n{'='*60}")
    print(f"Fitting complete! Processed {len(solution_files)} file(s).")
    print('='*60)


if __name__ == "__main__":
    main()
