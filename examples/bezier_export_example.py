#!/usr/bin/env python3
"""Simple example of Bezier trajectory export and usage."""

import os
import numpy as np
import matplotlib.pyplot as plt
from src.g1_robot import G1Robot
from src.export_utils import BezierTrajectoryExporter


def main():
    """Simple Bezier export example."""
    
    # Set matplotlib backend for interactive display without Qt
    import matplotlib
    matplotlib.use('TkAgg')
    
    # Setup robot
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
    mesh_dir = repo_root + "/rsc/g1"
    
    g1 = G1Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)
    
    # Load pre-solved solution
    solution_path = "results/g1_raw_solution.npz"
    
    if not os.path.exists(solution_path):
        print(f"Solution file {solution_path} not found!")
        print("Please run g1_config_example.py first.")
        return
    
    print("=== Loading Solution ===")
    data = np.load(solution_path, allow_pickle=True)
    sol = data['solution'].item()
    
    import pdb; pdb.set_trace()
    # Create Bezier exporter
    exporter = BezierTrajectoryExporter(g1, degree=5)
    
    # Get joint names
    base_joints = 2  # G1 is fixed-base
    joint_names = []
    for i in range(g1.nj_act):
        joint_id = i + base_joints
        if joint_id < len(g1.model.names):
            joint_names.append(g1.model.names[joint_id])
        else:
            joint_names.append(f"joint_{i}")
    
    # Export to YAML
    print("\n=== Exporting to YAML ===")
    output_path = "results/g1_bezier_trajectory.yaml"
    exporter.export_trajectory_to_yaml(sol, output_path, joint_names)
    
    # Load back and test
    print("\n=== Testing Loaded Trajectory ===")
    trajectory_data = exporter.load_trajectory_from_yaml(output_path)
    
    # Test evaluation at different times
    domain_name = list(trajectory_data['domains'].keys())[0]
    duration = trajectory_data['domains'][domain_name]['duration']
    
    print(f"Trajectory duration: {duration:.3f}s")
    
    # Evaluate at a few time points
    test_times = [0.0, duration/2, duration]
    for t in test_times:
        positions = exporter.evaluate_trajectory_at_time(
            trajectory_data, domain_name, t
        )
        print(f"t={t:.3f}s: {positions[:3]}...")  # Show first 3 joints
    
    # Create a simple plot
    print("\n=== Creating Plot ===")
    
    # Get original trajectory data for comparison
    domain_data = sol[domain_name]
    x_traj = domain_data['x']
    S = domain_data['S']
    N = x_traj.shape[1]
    original_times = np.linspace(0, S, N)
    base_size = g1.FLOATING_POS if not g1.planar else g1.PLANAR_FLOATING_POS
    original_joint_trajectories = x_traj[base_size:base_size+g1.nj_act, :]
    
    # Get control points for plotting
    control_points = np.zeros((g1.nj_act, exporter.degree + 1))
    for i, joint_name in enumerate(joint_names):
        domain_joints = trajectory_data['domains'][domain_name]['joints']
        joint_data = domain_joints[joint_name]
        control_points[i, :] = joint_data['control_points']
    
    # Use the plot_trajectory_comparison function from export_utils
    exporter.plot_trajectory_comparison(
        original_joint_trajectories, 
        control_points, 
        original_times, 
        joint_names, 
        "results/g1_bezier_plot.png"
    )
    
    # --- Velocity Comparison ---
    # Extract original joint velocities (actuated joints only)
    nq = g1.model.nq
    print(f"Debug: nq={nq}, base_size={base_size}, "
          f"g1.nj_act={g1.nj_act}")
    print(f"Debug: x_traj shape={x_traj.shape}")
    
    # Check array bounds
    # For velocities, use base_size=6 (not 7) since velocities 
    # don't use quaternions
    velocity_base_size = 6  # 3 pos + 3 vel for floating base
    start_idx = nq + velocity_base_size
    end_idx = nq + velocity_base_size + g1.nj_act
    print(f"Debug: velocity slice indices: {start_idx}:{end_idx}")
    
    if end_idx > x_traj.shape[0]:
        print(f"Warning: end_idx {end_idx} exceeds x_traj rows "
              f"{x_traj.shape[0]}")
        # Adjust to fit within bounds
        end_idx = x_traj.shape[0]
        actual_nj = end_idx - start_idx
        print(f"Adjusted to use {actual_nj} joints instead of {g1.nj_act}")
    else:
        actual_nj = g1.nj_act
    
    original_joint_velocities = x_traj[start_idx:end_idx, :]

    # Compute Bezier velocities analytically at the same time points
    def bezier_derivative(control_points, t):
        # control_points: (degree+1,)
        n = len(control_points) - 1
        dcp = n * (control_points[1:] - control_points[:-1])
        # Evaluate Bezier of degree n-1 at t
        val = 0.0
        for i, cp in enumerate(dcp):
            val += cp * exporter.bernstein_poly(t, i, n-1)
        return val

    bezier_velocities = np.zeros_like(original_joint_velocities)
    t_norms = (original_times - original_times[0]) / (original_times[-1] - original_times[0])
    duration = original_times[-1] - original_times[0]
    
    for j in range(actual_nj):
        cp = control_points[j, :]
        for k, t in enumerate(t_norms):
            # The derivative needs to be scaled by the duration
            bezier_velocities[j, k] = bezier_derivative(cp, t) / duration

    # Plot velocity comparison
    n_cols = min(4, actual_nj)
    n_rows = (actual_nj + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    for j in range(actual_nj):
        ax = axes[j]
        ax.plot(
            original_times, original_joint_velocities[j, :], 'ko-',
            markersize=4, label='Opt Velocity', alpha=0.7
        )
        ax.plot(
            original_times, bezier_velocities[j, :], 'b-',
            label='Bezier Velocity'
        )
        ax.set_title(f'{joint_names[j]}')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Velocity (rad/s)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    for j in range(actual_nj, len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    plt.savefig(
        'results/g1_bezier_velocity_comparison.png',
        dpi=300, bbox_inches='tight'
    )
    print(
        'Velocity comparison plot saved to '
        'results/g1_bezier_velocity_comparison.png'
    )
    plt.show()
    
    print("\n=== Export Complete ===")
    print(f"Bezier trajectory: {output_path}")
    print("Ready for robot control!")


if __name__ == "__main__":
    main() 