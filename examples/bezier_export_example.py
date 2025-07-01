#!/usr/bin/env python3
"""Simple example of Bezier trajectory export and usage from YAML solution."""

import os
import numpy as np
import matplotlib.pyplot as plt
import yaml
import argparse
from src.g1_robot import G1Robot
from src.export_utils import BezierTrajectoryExporter


def load_yaml_solution(yaml_path):
    """Load solution data from YAML file."""
    with open(yaml_path, 'r') as file:
        data = yaml.safe_load(file)
    
    # Extract key data
    T = data['T'][0]  # Duration
    bezier_coeffs = np.array(data['bezier_coeffs'])
    joint_order = data['joint_order']
    spline_order = data['spline_order']
    
    # Extract trajectory data
    q_data = data['q']
    v_data = data['v']
    
    # Convert to numpy arrays
    num_nodes = len(q_data)
    num_joints = len(joint_order)  # 21 actuated joints
    
    q_traj = np.zeros((num_joints, num_nodes))
    v_traj = np.zeros((num_joints, num_nodes))
    
    # Extract only actuated joint data (skip floating base)
    # G1 has 7 floating base DOFs + 21 actuated joints = 28 total
    floating_base_size = 7  # 3 pos + 4 quat for floating base
    vel_floating_base_size = 6  # 4 quat for floating base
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
        'joint_order': joint_order,
        'spline_order': spline_order,
        'q_traj': q_traj,
        'v_traj': v_traj,
        'num_nodes': num_nodes,
        'num_joints': num_joints
    }
    
    return solution


def get_bezier_labels_from_config(config_path):
    """Extract Bezier constraint labels from the config YAML for mixed_virtual_constraint."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    constraints = config.get('domain', {}).get('constraints', [])
    labels = []
    for c in constraints:
        if c.get('type') == 'mixed_virtual_constraint' and c.get('enabled', True):
            specs = c.get('constraint_specs', [])
            for spec in specs:
                ctype = spec.get('type')
                if ctype == 'joint':
                    indices = spec.get('indices', [])
                    for idx in indices:
                        labels.append(f'joint_{idx}')
                elif ctype in ['ee_pos', 'ee_ori']:
                    frame = spec.get('frame', 'unknown_frame')
                    axes = spec.get('axes', [0, 1, 2])
                    for axis in axes:
                        labels.append(f'{frame}_{ctype}_{axis}')
                elif ctype == 'com_pos':
                    axes = spec.get('axes', [0, 1, 2])
                    for axis in axes:
                        labels.append(f'com_pos_{axis}')
                else:
                    labels.append(ctype)
            break  # Only use the first enabled mixed_virtual_constraint
    return labels


def main():
    """Main function with command line argument parsing."""
    parser = argparse.ArgumentParser(
        description='Load YAML solution and plot Bezier trajectories'
    )
    parser.add_argument(
        '--yaml-path',
        default='results/single_support_config_solution.yaml',
        help='Path to YAML solution file'
    )
    parser.add_argument(
        '--config-path',
        default='configs/single_support_config.yaml',
        help='Path to config YAML file (for Bezier labels)'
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
    
    # Set matplotlib backend for interactive display without Qt
    import matplotlib
    matplotlib.use('TkAgg')
    
    # Setup robot
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
    mesh_dir = repo_root + "/rsc/g1"
    
    g1 = G1Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)

    # Load YAML solution
    if not os.path.exists(args.yaml_path):
        print(f"Solution file {args.yaml_path} not found!")
        return
    
    print("=== Loading YAML Solution ===")
    solution = load_yaml_solution(args.yaml_path)
    
    # Extract data
    T = solution['T']
    bezier_coeffs = solution['bezier_coeffs']
    joint_order = solution['joint_order']
    spline_order = solution['spline_order']
    q_traj = solution['q_traj']
    v_traj = solution['v_traj']
    num_nodes = solution['num_nodes']
    num_joints = solution['num_joints']
    
    print(f"Trajectory duration: {T:.3f}s")
    print(f"Number of nodes: {num_nodes}")
    print(f"Number of joints: {num_joints}")
    print(f"Bezier degree: {spline_order}")
    
    # Create time array
    node_idx = np.arange(num_nodes)
    times = node_idx / (num_nodes - 1) * T
    
    # Create Bezier exporter
    exporter = BezierTrajectoryExporter(g1, degree=spline_order)
    

    
    # Reshape coefficients for plotting
    control_points = bezier_coeffs.reshape((num_joints, spline_order + 1))
    
    # Create plots
    print("\n=== Creating Plots ===")
    
    # Get Bezier labels from config
    bezier_labels = get_bezier_labels_from_config(args.config_path)
    if len(bezier_labels) != num_joints:
        print(
            f"Warning: Number of Bezier labels ({len(bezier_labels)}) "
            f"does not match number of joints/constraints ({num_joints})! "
            f"Using joint_order as fallback."
        )
        bezier_labels = joint_order
    
    # Position comparison plot
    exporter.plot_trajectory_comparison(
        q_traj, 
        control_points, 
        times, 
        bezier_labels, 
        f"{args.output_dir}/g1_bezier_position_comparison.png"
    )
    
    # Velocity comparison
    print("\n=== Creating Velocity Comparison ===")
    
    # Compute Bezier velocities analytically
    def bezier_derivative(control_points, t):
        """Compute derivative of Bezier curve."""
        n = len(control_points) - 1
        dcp = n * (control_points[1:] - control_points[:-1])
        val = 0.0
        for i, cp in enumerate(dcp):
            binom = np.math.comb(n-1, i)
            val += cp * binom * (t**i) * ((1-t)**(n-1-i))
        return val
    
    bezier_velocities = np.zeros_like(v_traj)
    t_norms = times / T
    
    for j in range(num_joints):
        cp = control_points[j, :]
        for k, t in enumerate(t_norms):
            # Scale by duration since Bezier is parameterized on [0, 1]
            bezier_velocities[j, k] = bezier_derivative(cp, t) / T
    
    # Plot velocity comparison
    n_cols = min(4, num_joints)
    n_rows = (num_joints + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
    
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for j in range(num_joints):
        ax = axes[j]
        ax.plot(
            times, v_traj[j, :], 'ko-',
            markersize=4, label='Original Velocity', alpha=0.7
        )
        ax.plot(
            times, bezier_velocities[j, :], 'b-',
            label='Bezier Velocity'
        )
        ax.set_title(f'{bezier_labels[j]}')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Velocity (rad/s)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for j in range(num_joints, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(
        f'{args.output_dir}/g1_bezier_velocity_comparison.png',
        dpi=300, 
        bbox_inches='tight'
    )
    print(
        f'Velocity comparison plot saved to '
        f'{args.output_dir}/g1_bezier_velocity_comparison.png'
    )
    
    # Coefficient analysis plot
    print("\n=== Creating Coefficient Analysis ===")
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
    
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for j in range(num_joints):
        ax = axes[j]
        coeffs = control_points[j, :]
        ax.plot(range(len(coeffs)), coeffs, 'ro-', markersize=6)
        ax.set_title(f'{bezier_labels[j]} - Bezier Coefficients')
        ax.set_xlabel('Coefficient Index')
        ax.set_ylabel('Value (rad)')
        ax.grid(True, alpha=0.3)
        
        # Add coefficient values as text
        for i, coeff in enumerate(coeffs):
            ax.text(i, coeff, f'{coeff:.3f}',
                    ha='center', va='bottom', fontsize=8)
    
    # Hide unused subplots
    for j in range(num_joints, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(
        f'{args.output_dir}/g1_bezier_coefficients.png',
        dpi=300, bbox_inches='tight'
    )
    print(
        f'Coefficient analysis plot saved to '
        f'{args.output_dir}/g1_bezier_coefficients.png'
    )
    
    plt.show()
    
    print("\n=== Analysis Complete ===")
    print(f"YAML solution loaded from: {args.yaml_path}")
    if args.fit_bezier:
        print("Bezier curves were fitted to trajectory data")
    else:
        print("Used existing Bezier coefficients from solution")
    print("Plots saved to:", args.output_dir)


if __name__ == "__main__":
    main() 