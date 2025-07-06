import os
import numpy as np
import argparse
import yaml

from src.g1_robot import G1Robot
from src.optimizer import TrajectoryOptimizer
from src.trajectory_manager import TrajectoryManager
from src.hybrid_systems.config_parser import ConfigParser

def parse_gait_lib_config(filename):
    """Parse the Gait Library configuration file."""

    # Read in the yaml
    with open(filename, 'r') as file:
        return yaml.safe_load(file)['gait_lib']

def generate_gait_lib(gl_config, traj_config, config_name, hybrid_system, robot):
    """Generate a Gait Library using the config dict."""
    traj_manager = TrajectoryManager(robot, traj_config)

    # Make a new directory for the gait lib
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    os.makedirs(repo_root + "/results/gait_lib/", exist_ok=True)

    vel_cm = None
    for i in range(gl_config['num_gaits']):
        length_change = gl_config['length_change']

        opti = TrajectoryOptimizer(robot=robot)

        step_len = 0
        for domain_name, domain in hybrid_system.domains.items():
            # Adjust the constraints in the hybrid system
            if gl_config['length_direction'] == "decrease":
                length_change *= -1
            elif gl_config['length_direction'] != "increase":
                raise NotImplementedError("Only increase or decrease length direction supported for now!")

            domain.get_constraint_by_name(gl_config['length_constraint_name']).lower_bound[0] += length_change
            domain.get_constraint_by_name(gl_config['length_constraint_name']).upper_bound[0] += length_change
            step_len = domain.get_constraint_by_name(gl_config['length_constraint_name']).upper_bound[0]

        # Warm start with the most recent solve
        if i != 0:
            warm_start = f"results/gait_lib/result_{vel_cm}/{config_name}_solution_{vel_cm}.yaml"
        else:
            warm_start = gl_config['warm_start_file']

        sol, cost = opti.solve_with_warm_start_file(hybrid_system, traj_config, warm_start)

        # Compute foot velocity
        # TODO: Make this work with multiple domains
        T = sol['single_support']['S'][0]
        vel_cm = int((step_len / T) * 100)  # make it an int to put into the file names

        os.makedirs(repo_root + f"/results/gait_lib/result_{vel_cm}/", exist_ok=True)
        opti.export_nlp(hybrid_system, f"results/gait_lib/result_{vel_cm}/{config_name}_{vel_cm}_nlp_export.yaml")

        output_file = f"results/gait_lib/result_{vel_cm}/{config_name}_solution_{vel_cm}.yaml"
        plot_path = f"results/gait_lib/result_{vel_cm}/"
        traj_manager.export_trajectory(sol, hybrid_system, robot, output_file)

        # traj_manager.plot_from_yaml(output_file, plot_path)

        if gl_config['viz'] is True:
            print("Visualizing trajectory...")
            viz_gait(sol, robot, type="flat")   # TODO: Make type not hard-coded

    print(f"All gaits exported to {repo_root}/results/gait_lib/")

def viz_gait(sol, robot, type):
    # ----------------------------------- #
    # ---------- Visualization ---------- #
    # ----------------------------------- #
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
        if type == "stair" :
            print(
                "Detected stair configuration - adding stair box "
                "visualization"
            )
            # Initialize visualizer first
            robot.display_configuration(domain_data['x'][:robot.nq, 0])
            # Add three stair boxes
            height = 0.15
            if type == "downstair":
                height = -0.15
            robot.add_three_stair_boxes(stair_height=height)

        # Display the trajectory
        robot.display_trajectory(domain_data['x'], dt)

        # Optionally save the animation to a video file
        # Uncomment the following lines to save the animation:
        # robot.save_trajectory_animation(
        #     domain_data['x'], dt, "stair_climbing.mp4"
        # )  # Auto FPS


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
        '--gait_library_config',
        default="configs/flat_ground_library.yaml",
        help='Path to gait library configuration file '
             '(default: configs/flat_ground_library.yaml)'
    )
    # parser.add_argument(
    #     '--solution_warm_start',
    #     default=None,
    #     help='Path to solution warm start file.'
    # )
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

    # ----------------------------------------------- #
    # ---------- Setup Gait Library Config ---------- #
    # ----------------------------------------------- #
    gl_config = parse_gait_lib_config(args.gait_library_config)


    # ---------------------------------------------- #
    # ---------- Create Optimizer & Solve ---------- #
    # ---------------------------------------------- #
    print(f"===== Generating Gait Library for {config_name} =====")
    generate_gait_lib(gl_config, config, config_name, hybrid_system=hybrid_system_list[-1], robot=g1)



if __name__ == "__main__":
    main()