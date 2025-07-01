#!/usr/bin/env python3
"""Simple example of Bezier trajectory export and usage from YAML solution for mixed constraints."""

import os
import numpy as np
import matplotlib.pyplot as plt
import yaml
import argparse
from src.g1_robot import G1Robot
from src.export_utils import BezierTrajectoryExporter
from src.constraints.auxiliary.virtual_constraint import MixedVirtualConstraint


def load_yaml_solution(yaml_path):
    """Load solution data from YAML file."""
    with open(yaml_path, 'r') as file:
        data = yaml.safe_load(file)
    
    # Extract key data
    T = data['T'][0]  # Duration
    bezier_coeffs = np.array(data['bezier_coeffs'])
    
    # Get spline order from metadata if available, otherwise use default
    spline_order = data.get('spline_order', 5)  # Default Bezier degree
    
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
    
    # Create solution dictionary similar to NPZ format
    solution = {
        'T': T,
        'bezier_coeffs': bezier_coeffs,
        'spline_order': spline_order,
        'q_traj': q_traj,
        'v_traj': v_traj,
        'num_nodes': num_nodes,
        'num_joints': num_joints
    }
    
    return solution


def load_config_file(config_path):
    """Load configuration file to get mixed virtual constraint settings."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    # Find mixed virtual constraint configuration
    mixed_constraint_config = None
    for constraint in config['domain']['constraints']:
        if constraint.get('type') == 'mixed_virtual_constraint':
            mixed_constraint_config = constraint
            break

    if not mixed_constraint_config:
        raise ValueError("No mixed virtual constraint found in config file")

    return mixed_constraint_config


def create_mixed_virtual_constraint_from_config(robot, config_path):
    """Create mixed virtual constraint using configuration from config file."""
    # Load config
    mixed_constraint_config = load_config_file(config_path)
    
    # Extract parameters
    constraint_specs = mixed_constraint_config.get('constraint_specs', [])
    bezier_degree = mixed_constraint_config.get('bezier_degree', 5)
    enforce_velocity = mixed_constraint_config.get('enforce_velocity', True)
    
    # Calculate total number of constraints
    n_constraints = 0
    for spec in constraint_specs:
        if spec["type"] == "joint":
            n_constraints += len(spec["indices"])
        elif spec["type"] in ["ee_pos", "ee_ori", "com_pos"]:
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
        constraint_specs=constraint_specs,
        bezier_degree=bezier_degree,
        enforce_velocity=enforce_velocity
    ), constraint_specs


def fit_bezier_to_trajectory(trajectory, times, degree=5):
    """Fit Bezier curve to trajectory data using least squares."""
    from scipy.optimize import least_squares
    
    def bezier_function(t, coeffs):
        """Evaluate Bezier curve at time t."""
        n = len(coeffs) - 1
        val = 0.0
        for i, c in enumerate(coeffs):
            # Bernstein polynomial
            binom = np.math.comb(n, i)
            val += c * binom * (t**i) * ((1-t)**(n-i))
        return val
    
    def objective(coeffs):
        """Objective function for least squares fitting."""
        residuals = []
        for i, t in enumerate(times):
            predicted = bezier_function(t, coeffs)
            residuals.append(predicted - trajectory[i])
        return np.array(residuals)
    
    # Initial guess: linear interpolation
    coeffs_init = np.linspace(trajectory[0], trajectory[-1], degree + 1)
    
    # Fit using least squares
    result = least_squares(objective, coeffs_init)
    return result.x


def evaluate_mixed_constraints(robot, q_full, v_full, constraint_specs):
    """Evaluate mixed constraint values from full robot state."""
    # Update robot state
    robot.computeAllTerms(q_full, v_full)
    
    constraint_values = []
    constraint_names = []
    
    for spec in constraint_specs:
        if spec["type"] == "joint":
            # Joint constraints
            joint_indices = spec["indices"]
            q_joints = q_full[robot.FLOATING_POS + np.array(joint_indices)]
            constraint_values.extend(q_joints)
            constraint_names.extend([f"joint_{i}" for i in joint_indices])
            
        elif spec["type"] == "com_pos":
            # CoM position constraints
            axes = spec.get("axes", [0, 1, 2])
            com_pos = robot.data.com[0][axes]
            constraint_values.extend(com_pos)
            constraint_names.extend([f"com_{['x', 'y', 'z'][i]}" for i in axes])
            
        elif spec["type"] == "ee_pos":
            # End effector position constraints
            frame = spec["frame"]
            axes = spec.get("axes", [0, 1, 2])
            frame_id = robot.get_frame_id(frame)
            
            # Get frame position
            pos = robot.data.oMf[frame_id].translation
            constraint_values.extend(pos[axes])
            constraint_names.extend([
                f"{frame}_pos_{['x', 'y', 'z'][i]}" for i in axes
            ])
            
        elif spec["type"] == "ee_ori":
            # End effector orientation constraints
            frame = spec["frame"]
            axes = spec.get("axes", [0, 1, 2])
            frame_id = robot.get_frame_id(frame)
            
            # Get frame orientation (convert to Euler angles)
            ori = robot.data.oMf[frame_id].rotation
            
            # Convert rotation matrix to Euler angles (non-symbolic version)
            def matrix_to_rpy_numeric(R):
                """Convert rotation matrix to XYZ Euler angles (roll, pitch, yaw)."""
                roll = np.arctan2(R[2, 1], R[2, 2])
                pitch = np.arcsin(-R[2, 0])
                yaw = np.arctan2(R[1, 0], R[0, 0])
                return np.array([roll, pitch, yaw])
            
            euler = matrix_to_rpy_numeric(ori)
            constraint_values.extend(euler[axes])
            constraint_names.extend([
                f"{frame}_ori_{['roll', 'pitch', 'yaw'][i]}" for i in axes
            ])
    
    return np.array(constraint_values), constraint_names


def main():
    """Main function with command line argument parsing."""
    parser = argparse.ArgumentParser(
        description='Load YAML solution and plot Bezier trajectories for mixed constraints'
    )
    parser.add_argument(
        '--yaml-path', 
        default='results/single_support_config_solution.yaml',
        help='Path to YAML solution file'
    )
    parser.add_argument(
        '--config-path', 
        default='configs/single_support_config.yaml',
        help='Path to config file containing mixed virtual constraint settings'
    )
    parser.add_argument(
        '--fit-bezier', 
        action='store_true',
        default=False,
        help=('Fit Bezier curves to trajectory data instead of using '
              'existing coefficients')
    )
    parser.add_argument(
        '--degree', 
        type=int, 
        default=5,
        help='Bezier curve degree for fitting (default: 5)'
    )
    parser.add_argument(
        '--output-dir', 
        default='results',
        help='Output directory for plots'
    )
    
    args = parser.parse_args()
    
    # Set matplotlib backend for headless environment
    import matplotlib
    matplotlib.use('Agg')
    
    # Setup robot
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
    mesh_dir = repo_root + "/rsc/g1"
    
    g1 = G1Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)

    # Load YAML solution
    if not os.path.exists(args.yaml_path):
        print(f"Solution file {args.yaml_path} not found!")
        return
    
    # Load config
    if not os.path.exists(args.config_path):
        print(f"Config file {args.config_path} not found!")
        return
    
    print("=== Loading YAML Solution ===")
    solution = load_yaml_solution(args.yaml_path)
    
    print("=== Loading Config ===")
    mixed_constraint, constraint_specs = create_mixed_virtual_constraint_from_config(
        g1, args.config_path
    )
    
    # Extract data
    T = solution['T']
    bezier_coeffs = solution['bezier_coeffs']
    spline_order = solution['spline_order']
    num_nodes = solution['num_nodes']
    num_joints = solution['num_joints']
    
    print(f"Trajectory duration: {T:.3f}s")
    print(f"Number of nodes: {num_nodes}")
    print(f"Number of joints: {num_joints}")
    print(f"Bezier degree: {spline_order}")
    print(f"Mixed constraint specs: {constraint_specs}")
    
    # Create time array
    node_idx = np.arange(num_nodes)
    times = node_idx / (num_nodes - 1) * T
    
    # Evaluate mixed constraints for each node
    print("\n=== Evaluating Mixed Constraints ===")
    mixed_constraint_traj = []
    mixed_constraint_names = []
    
    # Load full trajectory data for constraint evaluation
    with open(args.yaml_path, 'r') as file:
        full_data = yaml.safe_load(file)
    
    q_full_data = full_data['q']
    v_full_data = full_data['v']
    
    for i in range(num_nodes):
        q_full = np.array(q_full_data[i])
        v_full = np.array(v_full_data[i])
        
        constraint_values, constraint_names = evaluate_mixed_constraints(
            g1, q_full, v_full, constraint_specs
        )
        
        if i == 0:
            mixed_constraint_names = constraint_names
        
        mixed_constraint_traj.append(constraint_values)
    
    mixed_constraint_traj = np.array(mixed_constraint_traj).T  # [n_constraints, n_nodes]
    n_mixed_constraints = mixed_constraint_traj.shape[0]
    
    print(f"Number of mixed constraints: {n_mixed_constraints}")
    print(f"Constraint names: {mixed_constraint_names}")
    
    if args.fit_bezier:
        print("\n=== Fitting Bezier Curves to Mixed Constraint Trajectory ===")
        # Fit Bezier curves to the mixed constraint trajectory data
        fitted_coeffs = np.zeros(n_mixed_constraints * (args.degree + 1))
        
        for i in range(n_mixed_constraints):
            constraint_traj = mixed_constraint_traj[i, :]
            # Normalize times to [0, 1] for Bezier fitting
            t_norm = times / T
            start_idx = i * (args.degree + 1)
            end_idx = (i + 1) * (args.degree + 1)
            fitted_coeffs[start_idx:end_idx] = \
                fit_bezier_to_trajectory(constraint_traj, t_norm, args.degree)
        
        bezier_coeffs = fitted_coeffs
        print("Bezier curves fitted to mixed constraint trajectory data")
    else:
        print("\n=== Using Existing Bezier Coefficients ===")
    
    # Reshape coefficients for plotting
    control_points = bezier_coeffs.reshape((n_mixed_constraints, spline_order + 1))
    
    # Create plots
    print("\n=== Creating Plots ===")
    
    # Position comparison plot for mixed constraints
    n_cols = min(4, n_mixed_constraints)
    n_rows = (n_mixed_constraints + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
    
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for j in range(n_mixed_constraints):
        ax = axes[j]
        ax.plot(
            times, mixed_constraint_traj[j, :], 'ko-',
            markersize=4, label='Original Trajectory', alpha=0.7
        )
        
        # Evaluate Bezier curve at fine grid
        t_fine = np.linspace(0, T, 200)
        t_norm_fine = t_fine / T
        bezier_values = []
        
        for t in t_norm_fine:
            val = 0.0
            for i, cp in enumerate(control_points[j, :]):
                binom = np.math.comb(spline_order, i)
                val += cp * binom * (t**i) * ((1-t)**(spline_order-i))
            bezier_values.append(val)
        
        ax.plot(t_fine, bezier_values, 'b-', label='Bezier Fit')
        ax.set_title(f'{mixed_constraint_names[j]}')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for j in range(n_mixed_constraints, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(
        f'{args.output_dir}/g1_mixed_constraint_bezier_comparison.png',
        dpi=300, bbox_inches='tight'
    )
    print(
        f'Mixed constraint comparison plot saved to '
        f'{args.output_dir}/g1_mixed_constraint_bezier_comparison.png'
    )
    
    # Coefficient analysis plot
    print("\n=== Creating Coefficient Analysis ===")
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
    
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for j in range(n_mixed_constraints):
        ax = axes[j]
        coeffs = control_points[j, :]
        ax.plot(range(len(coeffs)), coeffs, 'ro-', markersize=6)
        ax.set_title(f'{mixed_constraint_names[j]} - Bezier Coefficients')
        ax.set_xlabel('Coefficient Index')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
        
        # Add coefficient values as text
        for i, coeff in enumerate(coeffs):
            ax.text(i, coeff, f'{coeff:.3f}',
                    ha='center', va='bottom', fontsize=8)
    
    # Hide unused subplots
    for j in range(n_mixed_constraints, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(
        f'{args.output_dir}/g1_mixed_constraint_bezier_coefficients.png',
        dpi=300, bbox_inches='tight'
    )
    print(
        f'Coefficient analysis plot saved to '
        f'{args.output_dir}/g1_mixed_constraint_bezier_coefficients.png'
    )
    
    # Also create joint-only comparison for reference
    print("\n=== Creating Joint-Only Comparison ===")
    
    # Find joint constraints
    joint_constraint_indices = []
    for i, spec in enumerate(constraint_specs):
        if spec["type"] == "joint":
            joint_constraint_indices.extend(range(i, i + len(spec["indices"])))
    
    if joint_constraint_indices:
        joint_control_points = control_points[joint_constraint_indices, :]
        joint_traj = mixed_constraint_traj[joint_constraint_indices, :]
        joint_names = [mixed_constraint_names[i] for i in joint_constraint_indices]
        
        # Create custom joint-only plot
        n_joint_constraints = len(joint_constraint_indices)
        n_cols = min(4, n_joint_constraints)
        n_rows = (n_joint_constraints + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
        
        if n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()
        
        for j in range(n_joint_constraints):
            ax = axes[j]
            ax.plot(
                times, joint_traj[j, :], 'ko-',
                markersize=4, label='Original Trajectory', alpha=0.7
            )
            
            # Evaluate Bezier curve at fine grid
            t_fine = np.linspace(0, T, 200)
            t_norm_fine = t_fine / T
            bezier_values = []
            
            for t in t_norm_fine:
                val = 0.0
                for i, cp in enumerate(joint_control_points[j, :]):
                    binom = np.math.comb(spline_order, i)
                    val += cp * binom * (t**i) * ((1-t)**(spline_order-i))
                bezier_values.append(val)
            
            ax.plot(t_fine, bezier_values, 'b-', label='Bezier Fit')
            ax.set_title(f'{joint_names[j]}')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Value')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for j in range(n_joint_constraints, len(axes)):
            axes[j].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(
            f'{args.output_dir}/g1_mixed_constraint_joints_only.png',
            dpi=300, bbox_inches='tight'
        )
        print(
            f'Joint-only comparison plot saved to '
            f'{args.output_dir}/g1_mixed_constraint_joints_only.png'
        )
    
    print("\n=== Analysis Complete ===")
    print(f"YAML solution loaded from: {args.yaml_path}")
    print(f"Config loaded from: {args.config_path}")
    if args.fit_bezier:
        print("Bezier curves were fitted to mixed constraint trajectory data")
    else:
        print("Used existing Bezier coefficients from solution")
    print("Plots saved to:", args.output_dir)


if __name__ == "__main__":
    main() 