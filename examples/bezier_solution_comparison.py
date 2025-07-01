#!/usr/bin/env python3
"""Compare Bezier evaluation results with solution trajectory data."""

import os
import numpy as np
import matplotlib.pyplot as plt
import yaml
import argparse
from src.g1_robot import G1Robot
from src.constraints.auxiliary.virtual_constraint import JointVirtualConstraint
import casadi as ca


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

    q_full = np.zeros((28, num_nodes))
    v_full = np.zeros((27, num_nodes))
    
    # Extract only actuated joint data (skip floating base)
    # G1 has 7 floating base DOFs + 21 actuated joints = 28 total
    floating_base_size = 7  # 3 pos + 4 quat for floating base
    vel_floating_base_size = 6  # 6 for floating base
    for i in range(num_nodes):
        # Skip floating base, take only actuated joints
        start_idx = floating_base_size
        end_idx = floating_base_size + num_joints
        q_traj[:, i] = q_data[i][start_idx:end_idx]

        vel_start_idx = vel_floating_base_size
        vel_end_idx = vel_floating_base_size + num_joints
        v_traj[:, i] = v_data[i][vel_start_idx:vel_end_idx]

        q_full[:, i] = q_data[i]
        v_full[:, i] = v_data[i]
    
    return {
        'T': T,
        'bezier_coeffs': bezier_coeffs,
        'joint_order': joint_order,
        'spline_order': spline_order,
        'q_traj': q_traj,
        'v_traj': v_traj,
        'q_full': q_full,
        'v_full': v_full,
        'num_nodes': num_nodes,
        'num_joints': num_joints
    }


def load_config_file(config_path):
     """Load configuration file to get virtual constraint settings."""
     with open(config_path, 'r') as file:
          config = yaml.safe_load(file)

     # Find virtual constraint configuration
     virtual_constraint_config = None
     #     import pdb; pdb.set_trace()

     for constraint in config['domain']['constraints']:
          if constraint.get('type') == 'virtual_constraint':
               virtual_constraint_config = constraint
               break

     if not virtual_constraint_config:
          raise ValueError("No virtual constraint found in config file")

     return virtual_constraint_config


def create_virtual_constraint_from_config(robot, config_path):
    """Create virtual constraint using configuration from config file."""
    # Load config
    virtual_constraint_config = load_config_file(config_path)
    
    # Extract parameters
    target_joints = virtual_constraint_config.get('target_joints', [])
    bezier_degree = virtual_constraint_config.get('bezier_degree', 5)
    enforce_velocity = virtual_constraint_config.get('enforce_velocity', True)
    
    # Handle "all" case - use all actuated joints
    if target_joints == "all":
        target_joints = list(range(robot.nj_act))
    
    # Define index key for variables
    index_key = {
        "q": [0, 28],      # 7 floating base + 21 joints
        "v": [28, 55],     # 6 floating base + 21 joints  
        "bezier_coeffs": [1, 127],  # 21 joints * 6 coeffs (degree 5)
        "T": [0, 1]        # Duration
    }
    
    return JointVirtualConstraint(
        name=virtual_constraint_config.get('name', 'virtual_constraint'),
        robot=robot,
        index_key=index_key,
        target_joints=target_joints,
        bezier_degree=bezier_degree,
        enforce_velocity=enforce_velocity
    ), target_joints


def evaluate_bezier_trajectory(virtual_constraint, bezier_coeffs, T, 
                              num_nodes):
    """Evaluate Bezier trajectory at all nodes."""
    q_bezier = np.zeros((virtual_constraint.n_constraints, num_nodes))
    v_bezier = np.zeros((virtual_constraint.n_constraints, num_nodes))
    
    # Create auxiliary variables vector
    S = np.zeros(virtual_constraint.index_key["bezier_coeffs"][1])
    S[virtual_constraint.index_key["bezier_coeffs"][0]:virtual_constraint.index_key["bezier_coeffs"][1]] = bezier_coeffs
    S[virtual_constraint.index_key["T"][0]] = T
    
    for node_idx in range(num_nodes):
        # Normalized time
        t_norm = 0.0 if num_nodes == 1 else node_idx / (num_nodes - 1)
        
        for i in range(virtual_constraint.n_constraints):
            # Get coefficients for this joint
            coeffs = virtual_constraint.coeffs_for_constraint(i, S)
            
            # Evaluate position and velocity
            pos = virtual_constraint.bezier_function(t_norm, coeffs)
            vel = virtual_constraint.bezier_derivative_function(t_norm, coeffs)
            
            q_bezier[i, node_idx] = float(pos)
            # Scale velocity by duration since Bezier is parameterized on [0, 1]
            v_bezier[i, node_idx] = float(vel) / T
    
    return q_bezier, v_bezier


def evaluate_constraint_function_directly(virtual_constraint, solution_data, 
                                         target_joints):
    """Directly evaluate the constraint function to get constraint values."""
    
    # Extract data
    q_full = solution_data['q_full']
    v_full = solution_data['v_full']
    bezier_coeffs = solution_data['bezier_coeffs']
    T = solution_data['T']
    num_nodes = solution_data['num_nodes']
    
    # Create auxiliary variables vector
    S = np.zeros(virtual_constraint.index_key["bezier_coeffs"][1])
    S[virtual_constraint.index_key["bezier_coeffs"][0]:virtual_constraint.index_key["bezier_coeffs"][1]] = bezier_coeffs
    S[virtual_constraint.index_key["T"][0]] = T
    
    constraint_values = []
    
    for node_idx in range(num_nodes):
        # Create full state vector (including floating base)
        nq = virtual_constraint.robot.model.nq
        nv = virtual_constraint.robot.model.nv
        
        # Initialize with zeros for floating base
        x = np.zeros(nq + nv)
        
        # Set joint positions and velocities
        x[0:28] = q_full[:, node_idx]
        x[28:55] = v_full[:, node_idx]
        
        # Convert to CasADi DM objects for the constraint function
        x_dm = ca.DM(x)
        S_dm = ca.DM(S)
        
        # Evaluate constraint function directly
        g = virtual_constraint.constraint_function(x_dm, ca.DM([]), S_dm, node_idx)
        g_np = np.array(g).flatten()
        
        constraint_values.append(g_np)
    
    constraint_values = np.array(constraint_values)
    
    # Compute statistics
    max_violation = np.max(np.abs(constraint_values))
    mean_violation = np.mean(np.abs(constraint_values))
    rms_violation = np.sqrt(np.mean(constraint_values**2))
    
    # Check satisfaction
    lb = virtual_constraint.lower_bound
    ub = virtual_constraint.upper_bound
    satisfied = np.all((constraint_values >= lb) & (constraint_values <= ub), axis=1)
    satisfied_nodes = np.sum(satisfied)
    
    print("\n=== Direct Constraint Function Evaluation ===")
    print(f"Maximum violation: {max_violation:.6f}")
    print(f"Mean violation: {mean_violation:.6f}")
    print(f"RMS violation: {rms_violation:.6f}")
    print(f"Satisfied nodes: {satisfied_nodes}/{num_nodes}")
    
    # Print constraint values for first few nodes
    print("\nConstraint values for first 3 nodes:")
    for i in range(min(3, num_nodes)):
        print(f"Node {i}: {constraint_values[i]}")
    
    return constraint_values


def plot_comparison(q_solution, v_solution, q_bezier, v_bezier, 
                   joint_names, times, output_dir):
    """Plot comparison between solution and Bezier trajectories."""
    
    n_joints = len(joint_names)
    n_cols = min(4, n_joints)
    n_rows = (n_joints + n_cols - 1) // n_cols
    
    # Position comparison
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for j in range(n_joints):
        ax = axes[j]
        ax.plot(times, q_solution[j, :], 'ko-', 
                markersize=4, label='Solution', alpha=0.7)
        ax.plot(times, q_bezier[j, :], 'b-', 
                linewidth=2, label='Bezier')
        ax.set_title(f'{joint_names[j]} - Position')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Position (rad)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for j in range(n_joints, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/position_comparison.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    # Velocity comparison
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for j in range(n_joints):
        ax = axes[j]
        ax.plot(times, v_solution[j, :], 'ko-', 
                markersize=4, label='Solution', alpha=0.7)
        ax.plot(times, v_bezier[j, :], 'r-', 
                linewidth=2, label='Bezier')
        ax.set_title(f'{joint_names[j]} - Velocity')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Velocity (rad/s)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for j in range(n_joints, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/velocity_comparison.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    # Error analysis
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for j in range(n_joints):
        ax = axes[j]
        pos_error = q_solution[j, :] - q_bezier[j, :]
        vel_error = v_solution[j, :] - v_bezier[j, :]
        
        ax.plot(times, pos_error, 'b-', label='Position Error')
        ax.plot(times, vel_error, 'r-', label='Velocity Error')
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax.set_title(f'{joint_names[j]} - Error')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Error (rad/rad/s)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for j in range(n_joints, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/error_analysis.png', 
                dpi=300, bbox_inches='tight')
    plt.show()


def main():
    """Main function with command line argument parsing."""
    parser = argparse.ArgumentParser(
        description='Compare Bezier evaluation with solution trajectory'
    )
    parser.add_argument(
        '--yaml-path', 
        default='results/single_support_config_solution.yaml',
        help='Path to YAML solution file'
    )
    parser.add_argument(
        '--config-path', 
        default='configs/single_support_config.yaml',
        help='Path to config file containing virtual constraint settings'
    )
    parser.add_argument(
        '--output-dir', 
        default='results',
        help='Output directory for plots'
    )
    
    args = parser.parse_args()
    
    # Set matplotlib backend
    import matplotlib
    matplotlib.use('TkAgg')
    
    # Setup robot
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
    mesh_dir = repo_root + "/rsc/g1"
    
    g1 = G1Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)
    
    # Load solution
    if not os.path.exists(args.yaml_path):
        print(f"Solution file {args.yaml_path} not found!")
        return
    
    # Load config
    if not os.path.exists(args.config_path):
        print(f"Config file {args.config_path} not found!")
        return
    
    print("=== Loading Solution ===")
    solution_data = load_yaml_solution(args.yaml_path)
    
    print("=== Loading Config ===")
    virtual_constraint, target_joints = create_virtual_constraint_from_config(
        g1, args.config_path
    )
    
    print(f"Analyzing joints: {target_joints}")
    print(f"Bezier degree: {virtual_constraint.bezier_degree}")
    print(f"Enforce velocity: {virtual_constraint.enforce_velocity}")
    print(f"Trajectory duration: {solution_data['T']:.3f}s")
    print(f"Number of nodes: {solution_data['num_nodes']}")
    
    # Extract target joint data
    q_solution = solution_data['q_traj'][target_joints, :]
    v_solution = solution_data['v_traj'][target_joints, :]
    joint_names = [solution_data['joint_order'][i] for i in target_joints]
    
    # Evaluate Bezier trajectory
    print("\n=== Evaluating Bezier Trajectory ===")
    q_bezier, v_bezier = evaluate_bezier_trajectory(
        virtual_constraint, 
        solution_data['bezier_coeffs'], 
        solution_data['T'], 
        solution_data['num_nodes']
    )
    
    # Create time array
    times = np.linspace(0, solution_data['T'], solution_data['num_nodes'])
    
    # Plot comparison
#     print("\n=== Creating Comparison Plots ===")
    plot_comparison(q_solution, v_solution, q_bezier, v_bezier, 
                   joint_names, times, args.output_dir)
    
    # Direct constraint function evaluation
    constraint_values = evaluate_constraint_function_directly(
        virtual_constraint, solution_data, target_joints
    )

    print(constraint_values)
    
    # Print detailed statistics
    print("\n=== Detailed Statistics ===")
    for i, joint_name in enumerate(joint_names):
        pos_error = q_solution[i, :] - q_bezier[i, :]
        vel_error = v_solution[i, :] - v_bezier[i, :]
        
        print(f"\n{joint_name}:")
        print(f"  Position - Max error: {np.max(np.abs(pos_error)):.6f}, "
              f"RMS error: {np.sqrt(np.mean(pos_error**2)):.6f}")
        print(f"  Velocity - Max error: {np.max(np.abs(vel_error)):.6f}, "
              f"RMS error: {np.sqrt(np.mean(vel_error**2)):.6f}")
    
    print("\n=== Analysis Complete ===")
    print(f"Plots saved to: {args.output_dir}")
    print(f"Position comparison: {args.output_dir}/position_comparison.png")
    print(f"Velocity comparison: {args.output_dir}/velocity_comparison.png")
    print(f"Error analysis: {args.output_dir}/error_analysis.png")


if __name__ == "__main__":
    main() 