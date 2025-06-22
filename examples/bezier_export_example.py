#!/usr/bin/env python3
"""Simple example of Bezier trajectory export and usage."""

import os
import numpy as np
import matplotlib.pyplot as plt
from src.g1_robot import G1Robot
from src.export_utils import BezierTrajectoryExporter


def main():
    """Simple Bezier export example."""
    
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
    
    # Create Bezier exporter
    exporter = BezierTrajectoryExporter(g1, degree=5)
    
    # Get joint names
    base_size = 2  # G1 is fixed-base
    joint_names = []
    for i in range(g1.nj_act):
        joint_id = i + base_size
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
        positions = exporter.evaluate_trajectory_at_time(trajectory_data, domain_name, t)
        print(f"t={t:.3f}s: {positions[:3]}...")  # Show first 3 joints
    
    # Create a simple plot
    print("\n=== Creating Plot ===")
    
    # Get control points for plotting
    control_points = np.zeros((g1.nj_act, exporter.degree + 1))
    for i, joint_name in enumerate(joint_names):
        control_points[i, :] = trajectory_data['domains'][domain_name]['joints'][joint_name]['control_points']
    
    # Get original trajectory data for comparison
    domain_data = sol[domain_name]
    x_traj = domain_data['x']
    S = domain_data['S']
    N = x_traj.shape[1]
    original_times = np.linspace(0, S, N)
    original_joint_trajectories = x_traj[base_size:base_size+g1.nj_act, :]
    
    # Generate smooth trajectory for plotting
    smooth_times, smooth_traj = exporter.evaluate_bezier_trajectory(
        control_points, 0, duration, 100
    )
    
    # Create subplots for all joints
    n_cols = 4
    n_rows = (g1.nj_act + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for i in range(g1.nj_act):
        ax = axes[i]
        
        # Plot original trajectory
        ax.plot(original_times, original_joint_trajectories[i, :], 'ko-', 
                markersize=4, linewidth=1, label='Original', alpha=0.7)
        
        # Plot smooth Bezier trajectory
        ax.plot(smooth_times, smooth_traj[i, :], 'b-', linewidth=2, label='Bezier Fit')
        
        # Plot control points
        t_control = np.linspace(0, duration, exporter.degree + 1)
        ax.plot(t_control, control_points[i, :], 'ro', markersize=6, label='Control Points')
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Position (rad)')
        ax.set_title(f'{joint_names[i]}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(g1.nj_act, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig("results/g1_bezier_plot.png", dpi=300, bbox_inches='tight')
    print("Plot saved to results/g1_bezier_plot.png")
    plt.show()
    
    # Calculate and print fitting error
    print("\n=== Fitting Quality Analysis ===")
    
    # Interpolate original data to smooth time points for comparison
    from scipy.interpolate import interp1d
    
    total_error = 0.0
    max_error = 0.0
    
    for i in range(g1.nj_act):
        # Create interpolator for original data
        interp_func = interp1d(original_times, original_joint_trajectories[i, :], 
                              kind='linear', bounds_error=False, fill_value='extrapolate')
        
        # Evaluate original data at smooth time points
        original_at_smooth = interp_func(smooth_times)
        
        # Calculate errors
        errors = np.abs(smooth_traj[i, :] - original_at_smooth)
        mean_error = np.mean(errors)
        max_joint_error = np.max(errors)
        
        total_error += mean_error
        max_error = max(max_error, max_joint_error)
        
        print(f"{joint_names[i]}: mean error = {mean_error:.6f} rad, max error = {max_joint_error:.6f} rad")
    
    avg_error = total_error / g1.nj_act
    print(f"\nOverall: average mean error = {avg_error:.6f} rad, max error = {max_error:.6f} rad")
    
    if avg_error < 0.01:
        print("✓ Excellent fit!")
    elif avg_error < 0.05:
        print("✓ Good fit!")
    elif avg_error < 0.1:
        print("⚠ Acceptable fit, consider increasing Bezier degree")
    else:
        print("⚠ Poor fit, consider increasing Bezier degree or checking trajectory")
    
    print("\n=== Export Complete ===")
    print(f"Bezier trajectory: {output_path}")
    print("Ready for robot control!")


if __name__ == "__main__":
    main() 