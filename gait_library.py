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
    parser.add_argument(
        '--solution_warm_start',
        default=None,
        help='Path to solution warm start file.'
    )
    args = parser.parse_args()

    # --------------------------------- #
    # ---------- Setup robot ---------- #
    # --------------------------------- #
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
    mesh_dir = repo_root + "/rsc/g1"

    config_path = args.config

    # Extract config name from config path for use in filenames
    config_name = os.path.splitext(os.path.basename(config_path))[0]

    # Use G1Robot instead of base Robot class
    g1 = G1Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)

    # Get relabel matrix from G1Robot
    R = g1.get_relabel_matrix()

    # ------------------------------------------ #
    # ---------- Create Hybrid System ---------- #
    # ------------------------------------------ #
    config_parser = ConfigParser(g1)
    config = config_parser.load_config(config_path)

    # Add relabel matrix to the edge configuration
    if 'edges' in config and len(config['edges']) > 0:
        config['edges'][0]['relabel_matrix'] = R.tolist()

    # Create hybrid system with modified config
    hybrid_system_list = config_parser.create_hybrid_system_from_config(
        config, relabel_matrix={"impact": R}
    )

    # ---------------------------------------------- #
    # ---------- Create Optimizer & Solve ---------- #
    # ---------------------------------------------- #
    opti = TrajectoryOptimizer(robot=g1)

    sol, cost = opti.solve_with_warm_start_file(hybrid_system_list[-1], config, args.solution_warm_start)

    traj_manager = TrajectoryManager(g1, config)
    traj_manager.export_trajectory(sol, hybrid_system_list[-1], g1, f"results/{config_name}_solution.yaml")
    print(f"Solution exported to {repo_root}/results/{config_name}_solution.yaml")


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
            # Add three stair boxes
            height = 0.15
            if "downstair" in config_path.lower():
                height = -0.15
            g1.add_three_stair_boxes(stair_height=height)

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