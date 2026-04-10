import os
import sys
import numpy as np
import logging
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.g1_robot import G1Robot
from src.optimizer import TrajectoryOptimizer
from src.trajectory_manager import TrajectoryManager
import pinocchio as pin
from src.hybrid_systems.config_parser import ConfigParser

logger = logging.getLogger(__name__)

def verify_solution(sol):
    for domain in sol:
        if abs(np.linalg.norm(sol[domain]['x'][3:7]) - 1.0) > 1e-4:
            logger.warning("Solution created with un-normalized quaternion!")
            break

def main():
    """Example using config file to create hybrid system."""
    
    # Get the repository root directory
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='G1 Robot Trajectory Optimization'
    )
    parser.add_argument(
        '--config', '-c',
        default="configs/standing_running_config.yaml",
        help='Path to configuration file '
             '(default: configs/single_support_config.yaml)'
    )
    args = parser.parse_args()
    
    # Setup robot
    urdf_path = "/home/nzong8/traj_opt/unitree_ros/robots/g1_description/g1_29dof_rev_1_0.urdf"
    mesh_dir = "/home/nzong8/traj_opt/unitree_ros/robots/g1_description/"

    # Make config path relative to repo root
    config_path = os.path.join(repo_root, args.config)

    # Extract config name from config path for use in filenames
    config_name = os.path.splitext(os.path.basename(config_path))[0]

    # Extract folder structure from config path for organizing results
    config_dir = os.path.dirname(config_path)
    config_folder = os.path.basename(config_dir) if config_dir and config_dir != "configs" else None

    # Build the results directory path with timestamp to avoid overwriting
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if config_folder:
        results_dir = os.path.join(repo_root, f"examples/results/{config_folder}/{timestamp}_{config_name}/")
    else:
        results_dir = os.path.join(repo_root, f"examples/results/{timestamp}_{config_name}/")
    os.makedirs(results_dir, exist_ok=True)
    
    # Use G1Robot instead of base Robot class
    g1 = G1Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)

    # Initial configuration
    q0 = pin.neutral(g1.model)
    q0[2] += 0.78686375
    g1.display_configuration(q0)

    # Get relabel matrix from G1Robot
    R = g1.get_relabel_matrix()
    I = np.eye(R.shape[0], R.shape[1])
    
    frame_id = g1.get_frame_id("left_hand_palm_joint")
    pin.forwardKinematics(g1.model, g1.data, q0)
    pin.framesForwardKinematics(g1.model, g1.data, q0)
    desired_pos = g1.data.oMf[frame_id].translation
    desired_ori = g1.data.oMf[frame_id].rotation
   
    # Convert desired_ori to rpy
    desired_ori_rpy = pin.rpy.matrixToRpy(desired_ori)
    print("desired_ori_rpy: ", desired_ori_rpy)

    frame_id = g1.get_frame_id("right_ankle_roll_link")
    pin.forwardKinematics(g1.model, g1.data, q0)
    pin.framesForwardKinematics(g1.model, g1.data, q0)
    desired_pos = g1.data.oMf[frame_id].translation
    print("desired_pos: ", desired_pos)

    # Create hybrid system from config file
    config_parser = ConfigParser(g1)
    config = config_parser.load_config(config_path)
    
    # Create hybrid system with modified config
    hybrid_system_list = config_parser.create_hybrid_system_from_config(
        # TODO: Make this work for different edges.
        #   This should probably be read in from the yaml.
        config, relabel_matrix={"impact": R, "take_off": I},
    )

    # Create optimizer and solve
    opti = TrajectoryOptimizer(robot=g1)

    # Print system information
    print("\n=== Hybrid System Created from Config ===")
    for i in range(len(hybrid_system_list)):
        sys = hybrid_system_list[i]
        opti.export_nlp(sys, f"{results_dir}{config_name}_{i}_nlp_export.yaml")
        sys.print_domain_and_edges()

        # Print domain details
        for domain_name, domain in sys.domains.items():
            print(f"\n=== Domain: {domain_name} ===")
            domain.print_variable_idx_dict()
            domain.print_constraints_table()
            domain.print_costs_table()

    print("\n=== Optimization Settings ===")
    # Check for initial_guess_file in optimization section
    optimization_settings = config.get('optimization', {})
    initial_guess_file = optimization_settings.get('initial_guess_file', None)
    method = None
    has_fine_nodes = any(domain.get("fine_nodes", None) is not None for domain in config['domains'])
    if initial_guess_file and has_fine_nodes:
        method = "loaded_warm_start_fine"
    elif initial_guess_file:
        method = 'loaded_warm_start'
    elif has_fine_nodes:
        method = 'warm_start'
    else:
        method = 'standard'
    print(f"Method: {method}")

    # Solve based on optimization method
    yaml_solution_path = f"{results_dir}{config_name}_solution.yaml"
    traj_manager = TrajectoryManager(g1, config)
    if method == "loaded_warm_start_fine":
        sol, cost = opti.solve_with_warm_start_file_fine(
            hybrid_system_list, config, initial_guess_file)
        traj_manager.export_trajectory(
            sol, hybrid_system_list[1], g1,
            yaml_solution_path
        )
    elif method == 'loaded_warm_start':
        print("\n=== Using Warm-Start from File ===")
        sol, cost = opti.solve_with_warm_start_file(
            hybrid_system_list[0], config, initial_guess_file)
        traj_manager.export_trajectory(
            sol, hybrid_system_list[0], g1,
            yaml_solution_path
        )
    
    elif method == 'warm_start':
        print("\n=== Using Warm-Start Optimization ===")
        sol, cost = opti.solve_with_warm_start(hybrid_system_list)
        traj_manager.export_trajectory(
            sol, hybrid_system_list[1], g1,
            yaml_solution_path
        )
    else:  # standard
        print("\n=== Using Standard Optimization ===")
        sol, cost = opti.solve(hybrid_system_list[0])
        traj_manager.export_trajectory(
            sol, hybrid_system_list[0], g1,
            yaml_solution_path
        )
    print("\nOptimization completed!")
    print(f"Cost: {cost}")

    verify_solution(sol)

    # traj_manager.visualize_trajectory(sol, save_path=f"{results_dir}{config_name}_solution.png")

    # Export raw solution for later debugging
    print("\n=== Exporting Raw Solution ===")
    solution_path = f"{results_dir}{config_name}_raw_solution.npz"
    
    # Save solution data
    np.savez(solution_path,
             solution=sol,
             cost=cost,
             robot_nq=g1.nq,
             robot_nj_act=g1.nj_act,
             robot_planar=g1.planar)
    
    print(f"Raw solution exported to {solution_path}")

    # Combine all domain trajectories for unified visualization
    combined_trajectory = []
    combined_dt = []
    total_time = 0.0
    
    print("\n=== Combining Domain Trajectories ===")
    for domain_name, domain_data in sol.items():
        N = domain_data['x'].shape[1]
        # Extract time from auxiliary variables (first element is time T)
        S = domain_data['S']
        if isinstance(S, (list, np.ndarray)) and len(S) > 0:
            time_value = float(S[0])
        else:
            time_value = float(S)
        dt_domain = time_value / N
        total_time += time_value
        print(f"Domain {domain_name}: {N} nodes, dt={dt_domain:.3f}s, domain_time={time_value:.3f}s")

        # Add this domain's trajectory to the combined list
        for i in range(N):
            combined_trajectory.append(domain_data['x'][:, i])
            combined_dt.append(dt_domain)
    
    # Convert to numpy array
    combined_trajectory = np.column_stack(combined_trajectory)
    total_nodes = combined_trajectory.shape[1]
    average_dt = total_time / total_nodes
    
    print(f"\nCombined trajectory: {total_nodes} total nodes, avg_dt={average_dt:.3f}s, total_time={total_time:.3f}s")

    # Check if this is a stair configuration and add stair box visualization
    if "stair" in config_path.lower():
        print(
            "Detected stair configuration - adding stair box "
            "visualization"
        )
        # Initialize visualizer with first configuration
        g1.display_configuration(combined_trajectory[:g1.nq, 0])
        
        # Get stair configuration
        stair_config = config.get('stair_config', None)
        stair_height = 0.15  # Default fallback
        
        if stair_config is not None:
            stair_height = stair_config.get('step_height', stair_height)
            print(f"Using stair config: step_height={stair_height}")
            
            # For downstair configurations, use negative height
            if "downstair" in config_path.lower():
                stair_height = -abs(stair_height)
                print(f"Downstair detected, using negative height: {stair_height}")
            
            # Pass the full stair configuration for flexible positioning
            g1.add_three_stair_boxes(stair_height=stair_height, stair_config=stair_config)
        else:
            print(f"Using default stair height: {stair_height}")
            g1.add_three_stair_boxes(stair_height=stair_height)
    else:
        # Initialize visualizer with first configuration
        g1.display_configuration(combined_trajectory[:g1.nq, 0])

    # Plot the trajectories
    save_path = results_dir + config_name + "_"
    traj_manager.plot_from_yaml(yaml_solution_path, hybrid_system_list[0].domain_sequence, save_path)

    # Display the combined trajectory
    print("\nDisplaying combined trajectory for all domains...")
    g1.display_trajectory(combined_trajectory, combined_dt)

    # TODO: Save a video of the trajectory display

if __name__ == "__main__":
    main() 