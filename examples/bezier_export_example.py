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
    
    if args.fit_bezier:
        print("\n=== Fitting Bezier Curves to Trajectory ===")
        # Fit Bezier curves to the trajectory data
        fitted_coeffs = np.zeros_like(bezier_coeffs)
        
        for i in range(num_joints):
            joint_traj = q_traj[i, :]
            # Normalize times to [0, 1] for Bezier fitting
            t_norm = times / T
            start_idx = i * (spline_order + 1)
            end_idx = (i + 1) * (spline_order + 1)
            fitted_coeffs[start_idx:end_idx] = \
                fit_bezier_to_trajectory(joint_traj, t_norm, args.degree)
        
        bezier_coeffs = fitted_coeffs
        print("Bezier curves fitted to trajectory data")
    else:
        print("\n=== Using Existing Bezier Coefficients ===")
    
    # Reshape coefficients for plotting
    control_points = bezier_coeffs.reshape((num_joints, spline_order + 1))
    
    # Create plots
    print("\n=== Creating Plots ===")
    
    # Position comparison plot
    exporter.plot_trajectory_comparison(
        q_traj, 
        control_points, 
        times, 
        joint_order, 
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
        ax.set_title(f'{joint_order[j]}')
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
        dpi=300, bbox_inches='tight'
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
        ax.set_title(f'{joint_order[j]} - Bezier Coefficients')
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