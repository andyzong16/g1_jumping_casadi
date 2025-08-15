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
    
    # Extract config name from config path for use in filenames
    config_name = os.path.splitext(os.path.basename(config_path))[0]
    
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
        opti.export_nlp(sys, f"results/{config_name}_{i}_nlp_export.yaml")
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
    traj_manager = TrajectoryManager(g1)
    if method == "loaded_warm_start_fine":
        sol, cost = opti.solve_with_warm_start_file_fine(
            hybrid_system_list, config, initial_guess_file)
        traj_manager.export_trajectory(
            sol, hybrid_system_list[1], g1,
            f"results/{config_name}_solution.yaml"
        )
    elif method == 'loaded_warm_start':
        print("\n=== Using Warm-Start from File ===")
        sol, cost = opti.solve_with_warm_start_file(
            hybrid_system_list[0], config, initial_guess_file)
        traj_manager.export_trajectory(
            sol, hybrid_system_list[0], g1,
            f"results/{config_name}_solution.yaml"
        )
    
    elif method == 'warm_start':
        print("\n=== Using Warm-Start Optimization ===")
        sol, cost = opti.solve_with_warm_start(hybrid_system_list)
        traj_manager.export_trajectory(
            sol, hybrid_system_list[1], g1,
            f"results/{config_name}_solution.yaml"
        )
    else:  # standard
        print("\n=== Using Standard Optimization ===")
        sol, cost = opti.solve(hybrid_system_list[0])
        traj_manager.export_trajectory(
            sol, hybrid_system_list[0], g1,
            f"results/{config_name}_solution.yaml"
        )
    print("\nOptimization completed!")
    print(f"Cost: {cost}")

    # traj_manager.visualize_trajectory(sol, save_path=f"results/{config_name}_solution.png")

    # Export raw solution for later debugging
    print("\n=== Exporting Raw Solution ===")
    solution_path = f"results/{config_name}_raw_solution.npz"
    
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

        # Check if this is a stair configuration and add stair box visualization
        if "stair" in config_path.lower():
            print(
                "Detected stair configuration - adding stair box "
                "visualization"
            )
            # Initialize visualizer first
            g1.display_configuration(domain_data['x'][:g1.nq, 0])
            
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

        # Display the trajectory
        g1.display_trajectory(domain_data['x'], dt)

        # Optionally save the animation to a video file
        # Uncomment the following lines to save the animation:
        g1.save_trajectory_animation(
            domain_data['x'], dt, "stair_climbing.mp4"
        )  # Auto FPS
        # g1.save_trajectory_animation(
        #     domain_data['x'], dt, "stair_climbing.mp4", fps=30
        # )  # Custom FPS


if __name__ == "__main__":
    main() 