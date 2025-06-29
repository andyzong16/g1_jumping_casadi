import os
import numpy as np
import argparse
from src.g1_robot import G1Robot
from src.optimizer import TrajectoryOptimizer
from src.trajectory_manager import TrajectoryManager
import pinocchio as pin
from src.hybrid_systems.config_parser import ConfigParser


def main():
    """Example using config file to create hybrid system."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='G1 Robot Trajectory Optimization'
    )
    parser.add_argument(
        '--config', '-c',
        default="configs/single_support_config.yaml",
        help='Path to configuration file '
             '(default: configs/single_support_config.yaml)'
    )
    args = parser.parse_args()
    
    # Setup robot
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
    mesh_dir = repo_root + "/rsc/g1"

    config_path = args.config
    
    # Use G1Robot instead of base Robot class
    g1 = G1Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)

    # Initial configuration
    q0 = pin.neutral(g1.model)
    q0[2] += 0.78686375
    g1.display_configuration(q0)

    # Get relabel matrix from G1Robot
    R = g1.get_relabel_matrix()
    
    frame_id = g1.get_frame_id("right_toe")
    pin.forwardKinematics(g1.model, g1.data, q0)
    pin.framesForwardKinematics(g1.model, g1.data, q0)
    desired_pos = g1.data.oMf[frame_id].translation
    desired_ori = g1.data.oMf[frame_id].rotation
    print("desired_pos: ", desired_pos)
    # Convert desired_ori to rpy
    desired_ori_rpy = pin.rpy.matrixToRpy(desired_ori)
    print("desired_ori_rpy: ", desired_ori_rpy)

    frame_id = g1.get_frame_id("right_heel")
    pin.forwardKinematics(g1.model, g1.data, q0)
    pin.framesForwardKinematics(g1.model, g1.data, q0)
    desired_pos = g1.data.oMf[frame_id].translation
    print("desired_pos: ", desired_pos)

    # Create hybrid system from config file
    config_parser = ConfigParser(g1)
    config = config_parser.load_config(config_path)
    
    # Add relabel matrix to the edge configuration
    if 'edges' in config and len(config['edges']) > 0:
        config['edges'][0]['relabel_matrix'] = R.tolist()
    
    # Create hybrid system with modified config
    hybrid_system = config_parser.create_hybrid_system_from_config(
        config, relabel_matrix={"impact": R}
    )
    
    # Export NLP to YAML file
    opti = TrajectoryOptimizer(robot=g1)
    opti.export_nlp(hybrid_system, "results/g1_nlp_export.yaml")
    
    # Print system information
    print("\n=== Hybrid System Created from Config ===")
    hybrid_system.print_domain_and_edges()
    
    # Print domain details
    for domain_name, domain in hybrid_system.domains.items():
        print(f"\n=== Domain: {domain_name} ===")
        domain.print_variable_idx_dict()
        domain.print_constraints_table()
        domain.print_costs_table()
    
    # Create optimizer and solve
    opti = TrajectoryOptimizer(robot=g1)
    sol, cost = opti.solve(hybrid_system)
    
    print("\nOptimization completed!")
    print(f"Cost: {cost}")
    
    traj_manager = TrajectoryManager(g1)
    traj_manager.export_trajectory(
        sol, hybrid_system, g1, "results/g1_solution.yaml"
    )
    # traj_manager.visualize_trajectory(sol, save_path="results/g1_solution.png")

    # Export raw solution for later debugging
    print("\n=== Exporting Raw Solution ===")
    solution_path = "results/g1_raw_solution.npz"
    
    # Save solution data
    np.savez(solution_path,
             solution=sol,
             cost=cost,
             robot_nq=g1.nq,
             robot_nj_act=g1.nj_act,
             robot_planar=g1.planar)
    
    print(f"Raw solution exported to {solution_path}")

    # 3D visualization for each domain
    for domain_name, domain_data in sol.items():
        N = domain_data['x'].shape[1]
        # Extract time from auxiliary variables (first element is time T)
        S = domain_data['S']
        if isinstance(S, (list, np.ndarray)) and len(S) > 0:
            time_value = float(S[0])
        else:
            time_value = float(S)
        dt = time_value / N
        print(f"Domain {domain_name}: {N} nodes, dt={dt:.3f}s")
        
        # Check if this is a stair configuration and add stair box
        if "stair" in config_path.lower():
            print("Detected stair configuration - adding stair box "
                  "visualization")
            # Initialize visualizer first
            g1.display_configuration(domain_data['x'][:g1.nq, 0])
            # Add three stair boxes
            g1.add_three_stair_boxes()  # Add three stair boxes with dark brown color
        
        # Display the trajectory
        g1.display_trajectory(domain_data['x'], dt)
        
        # Optionally save the animation to a video file
        # Uncomment the following lines to save the animation:
        g1.save_trajectory_animation(domain_data['x'], dt, "stair_climbing.mp4")  # Auto FPS
        # g1.save_trajectory_animation(domain_data['x'], dt, "stair_climbing.mp4", fps=30)  # Custom FPS


if __name__ == "__main__":
    main() 