#!/usr/bin/env python3
"""Inspect Bezier polynomial coefficients from virtual constraint optimization."""

import os
import numpy as np
import matplotlib.pyplot as plt
import yaml
from src.g1_robot import G1Robot


def load_solution_data():
    """Load the optimization solution data."""
    solution_path = "results/g1_raw_solution.npz"
    
    if not os.path.exists(solution_path):
        print(f"Solution file {solution_path} not found!")
        print("Please run g1_config_example.py first.")
        return None
    
    print("=== Loading Solution ===")
    data = np.load(solution_path, allow_pickle=True)
    sol = data['solution'].item()
    return sol


def extract_bezier_coefficients(sol):
    """Extract Bezier coefficients from auxiliary variables."""
    bezier_data = {}
    
    for domain_name, domain_data in sol.items():
        S = domain_data['S']
        
        # Extract time and Bezier coefficients
        if isinstance(S, (list, np.ndarray)) and len(S) > 1:
            time_value = float(S[0])
            bezier_coeffs = S[1:]  # Skip time variable
        else:
            time_value = float(S)
            bezier_coeffs = np.array([])
        
        bezier_data[domain_name] = {
            'time': time_value,
            'coefficients': bezier_coeffs
        }
    
    return bezier_data


def analyze_bezier_coefficients(bezier_data, robot):
    """Analyze the Bezier coefficients."""
    print("\n=== Bezier Coefficient Analysis ===")
    
    for domain_name, data in bezier_data.items():
        print(f"\nDomain: {domain_name}")
        print(f"Duration: {data['time']:.3f}s")
        
        coeffs = data['coefficients']
        if len(coeffs) == 0:
            print("No Bezier coefficients found!")
            continue
        
        # Assuming 5-degree Bezier polynomials (6 coefficients per joint)
        bezier_degree = 5
        n_coeffs_per_joint = bezier_degree + 1
        n_joints = len(coeffs) // n_coeffs_per_joint
        
        print(f"Number of joints: {n_joints}")
        print(f"Coefficients per joint: {n_coeffs_per_joint}")
        print(f"Total coefficients: {len(coeffs)}")
        
        # Get joint names
        actuated_joint_names = robot.model.names[2:2+n_joints]
        
        print("\nCoefficient values:")
        for i in range(n_joints):
            joint_name = actuated_joint_names[i] if i < len(actuated_joint_names) else f"joint_{i}"
            start_idx = i * n_coeffs_per_joint
            end_idx = start_idx + n_coeffs_per_joint
            joint_coeffs = coeffs[start_idx:end_idx]
            
            print(f"  {joint_name}: {joint_coeffs}")

        import pdb; pdb.set_trace()

def evaluate_bezier_trajectory(coefficients, t_norm, degree=5):
    """Evaluate Bezier curve at normalized time t_norm."""
    if len(coefficients) != degree + 1:
        raise ValueError(f"Expected {degree + 1} coefficients, got {len(coefficients)}")
    
    # Compute Bernstein polynomials
    result = 0.0
    for i, coeff in enumerate(coefficients):
        # Binomial coefficient C(degree, i)
        binom = np.math.comb(degree, i)
        bernstein = binom * (t_norm ** i) * ((1 - t_norm) ** (degree - i))
        result += coeff * bernstein
    
    return result


def evaluate_bezier_derivative(coefficients, t_norm, degree=5):
    """Evaluate derivative of Bezier curve at normalized time t_norm."""
    if len(coefficients) != degree + 1:
        raise ValueError(f"Expected {degree + 1} coefficients, got {len(coefficients)}")
    
    # Derivative of Bezier curve
    result = 0.0
    for i in range(degree):
        # Binomial coefficient C(degree-1, i)
        binom = np.math.comb(degree - 1, i)
        bernstein = binom * (t_norm ** i) * ((1 - t_norm) ** (degree - 1 - i))
        # Coefficient difference
        coeff_diff = degree * (coefficients[i + 1] - coefficients[i])
        result += coeff_diff * bernstein
    
    return result


def plot_bezier_trajectories(bezier_data, robot, sol):
    """Plot Bezier trajectories and compare with optimization results."""
    print("\n=== Creating Plots ===")
    
    for domain_name, data in bezier_data.items():
        coeffs = data['coefficients']
        duration = data['time']
        
        if len(coeffs) == 0:
            print(f"No coefficients for domain {domain_name}")
            continue
        
        # Get optimization trajectory for comparison
        domain_data = sol[domain_name]
        x_traj = domain_data['x']
        N = x_traj.shape[1]
        opt_times = np.linspace(0, duration, N)
        
        # Extract joint positions from optimization
        nq = robot.model.nq
        q_traj = x_traj[:nq, :]  # Position trajectories
        v_traj = x_traj[nq:, :]  # Velocity trajectories
        
        # Get actuated joint indices (skip base)
        base_size = 4 if robot.planar else 7  # Skip floating base
        actuated_joint_names = robot.model.names[2:]
        n_joints = len(actuated_joint_names)
        
        # Extract joint positions and velocities
        joint_positions = q_traj[base_size:base_size+n_joints, :]
        joint_velocities = v_traj[3:3+n_joints, :]  # Skip base velocities
        
        # Bezier parameters
        bezier_degree = 5
        n_coeffs_per_joint = bezier_degree + 1
        
        # Create fine time grid for smooth Bezier curves
        n_fine = 200
        fine_times = np.linspace(0, duration, n_fine)
        fine_t_norm = fine_times / duration
        
        # Evaluate Bezier trajectories
        bezier_positions = np.zeros((n_joints, n_fine))
        bezier_velocities = np.zeros((n_joints, n_fine))
        
        for i in range(n_joints):
            start_idx = i * n_coeffs_per_joint
            end_idx = start_idx + n_coeffs_per_joint
            joint_coeffs = coeffs[start_idx:end_idx]
            
            # Evaluate positions
            for j, t_norm in enumerate(fine_t_norm):
                bezier_positions[i, j] = evaluate_bezier_trajectory(joint_coeffs, t_norm)
            
            # Evaluate velocities (derivative)
            for j, t_norm in enumerate(fine_t_norm):
                bezier_velocities[i, j] = evaluate_bezier_derivative(joint_coeffs, t_norm) / duration
        
        # Create plots
        n_cols = min(4, n_joints)
        n_rows = (n_joints + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
        if n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()
        
        for i in range(n_joints):
            ax = axes[i]
            joint_name = actuated_joint_names[i] if i < len(actuated_joint_names) else f"joint_{i}"
            
            # Plot positions
            ax.plot(opt_times, joint_positions[i, :], 'ko', 
                   markersize=4, label='Optimization', alpha=0.7)
            ax.plot(fine_times, bezier_positions[i, :], 'b-', 
                   linewidth=2, label='Bezier')
            
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Position (rad)')
            ax.set_title(f'{joint_name} - Position')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_joints, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(f'results/bezier_analysis_{domain_name}_positions.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        # Velocity plots
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
        if n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()
        
        for i in range(n_joints):
            ax = axes[i]
            joint_name = actuated_joint_names[i] if i < len(actuated_joint_names) else f"joint_{i}"
            
            # Plot velocities
            ax.plot(opt_times, joint_velocities[i, :], 'ko', 
                   markersize=4, label='Optimization', alpha=0.7)
            ax.plot(fine_times, bezier_velocities[i, :], 'b-', 
                   linewidth=2, label='Bezier')
            
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Velocity (rad/s)')
            ax.set_title(f'{joint_name} - Velocity')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_joints, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(f'results/bezier_analysis_{domain_name}_velocities.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()


def export_bezier_coefficients_yaml(bezier_data, robot):
    """Export Bezier coefficients to a clean YAML file."""
    print("\n=== Exporting Bezier Coefficients ===")
    
    export_data = {
        'metadata': {
            'robot': 'G1',
            'bezier_degree': 5,
            'description': 'Bezier coefficients from virtual constraint optimization'
        },
        'domains': {}
    }
    
    for domain_name, data in bezier_data.items():
        coeffs = data['coefficients']
        duration = data['time']
        
        if len(coeffs) == 0:
            continue
        
        # Get joint names
        bezier_degree = 5
        n_coeffs_per_joint = bezier_degree + 1
        n_joints = len(coeffs) // n_coeffs_per_joint
        actuated_joint_names = robot.model.names[2:2+n_joints]
        
        domain_info = {
            'duration': duration,
            'n_joints': n_joints,
            'bezier_degree': bezier_degree,
            'joints': {}
        }
        
        for i in range(n_joints):
            joint_name = actuated_joint_names[i] if i < len(actuated_joint_names) else f"joint_{i}"
            start_idx = i * n_coeffs_per_joint
            end_idx = start_idx + n_coeffs_per_joint
            joint_coeffs = coeffs[start_idx:end_idx]
            
            domain_info['joints'][joint_name] = {
                'coefficients': joint_coeffs.tolist(),
                'start_value': float(joint_coeffs[0]),
                'end_value': float(joint_coeffs[-1])
            }
        
        export_data['domains'][domain_name] = domain_info
    
    # Write to YAML file
    output_path = "results/virtual_constraint_bezier_coefficients.yaml"
    with open(output_path, 'w') as f:
        yaml.dump(export_data, f, default_flow_style=False, indent=2)
    
    print(f"Bezier coefficients exported to {output_path}")


def main():
    """Main function to inspect Bezier coefficients."""
    
    # Setup robot
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
    mesh_dir = repo_root + "/rsc/g1"
    
    g1 = G1Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)
    
    # Load solution data
    sol = load_solution_data()
    if sol is None:
        return
    
    # Extract Bezier coefficients
    bezier_data = extract_bezier_coefficients(sol)

    import pdb; pdb.set_trace()
    
    # Analyze coefficients
    analyze_bezier_coefficients(bezier_data, g1)
    
    # Create plots
    plot_bezier_trajectories(bezier_data, g1, sol)
    
    # Export to YAML
    export_bezier_coefficients_yaml(bezier_data, g1)
    
    print("\n=== Analysis Complete ===")
    print("Check the generated plots and YAML file for detailed results.")


if __name__ == "__main__":
    main() 