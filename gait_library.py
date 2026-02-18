import os
import numpy as np
import argparse
import yaml
import copy
import shutil
from datetime import datetime

from src.g1_robot import G1Robot
from src.optimizer import TrajectoryOptimizer
from src.trajectory_manager import TrajectoryManager
from src.hybrid_systems.config_parser import ConfigParser

def find_warm_start_solution(config_path):
    """Auto-discover the newest solution file from the results directory.

    Uses the same results-directory convention as fit_virtual_constraints.py
    to find the most recent timestamped run folder, then locates the solution
    YAML file within it.

    Args:
        config_path: Path to the trajectory config YAML file.

    Returns:
        Path to the discovered solution file as a string.

    Raises:
        FileNotFoundError: If no results directory, runs, or solution files are found.
    """
    config_dir = os.path.dirname(config_path)
    config_folder = os.path.basename(config_dir) if config_dir and config_dir != "configs" else None

    if config_folder:
        base_results_dir = os.path.join("results", config_folder)
    else:
        base_results_dir = "results"

    if not os.path.isdir(base_results_dir):
        raise FileNotFoundError(f"Results directory not found: {base_results_dir}")

    # Find newest timestamped subdirectory
    subdirs = [
        d for d in os.listdir(base_results_dir)
        if os.path.isdir(os.path.join(base_results_dir, d))
    ]
    if not subdirs:
        raise FileNotFoundError(f"No run directories found in: {base_results_dir}")

    subdirs.sort()
    newest_dir = os.path.join(base_results_dir, subdirs[-1])

    # Find solution YAML files, excluding _fitted and _nlp_export variants
    solution_files = [
        f for f in sorted(os.listdir(newest_dir))
        if "solution" in f and f.endswith(".yaml")
        and "_fitted" not in f and "_nlp_export" not in f
    ]
    if not solution_files:
        raise FileNotFoundError(f"No solution files found in: {newest_dir}")

    return os.path.join(newest_dir, solution_files[0])

def parse_gait_lib_config(filename):
    """Parse the Gait Library configuration file."""

    # Read in the yaml
    with open(filename, 'r') as file:
        return yaml.safe_load(file)['gait_lib']

def generate_gait_lib(gl_config, traj_config, config_name, config_path, hybrid_system, robot):
    """Generate a Gait Library using the config dict."""
    traj_manager = TrajectoryManager(robot, traj_config)

    # Detect if this is a stair configuration
    is_stair_config = 'stair_config' in traj_config
    config_type = "stair" if is_stair_config else "flat"

    print(f"Detected configuration type: {config_type}")

    # Set up results directory with timestamp
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Extract folder name from config path if it exists
    config_dir = os.path.dirname(config_path)
    config_folder = os.path.basename(config_dir) if config_dir and config_dir != "configs" else None

    # Resolve warm start file before creating the new results directory,
    # otherwise auto-discovery would find the empty just-created folder.
    warmstart_file = gl_config.get('warm_start_file', None)
    if warmstart_file is None:
        warmstart_file = find_warm_start_solution(config_path)
        print(f"Auto-discovered warm start: {warmstart_file}")

    # Build the timestamped results directory path
    if config_folder:
        gait_lib_dir = repo_root + f"/results/{config_folder}/{timestamp}_{config_name}/"
    else:
        gait_lib_dir = repo_root + f"/results/{timestamp}_{config_name}/"
    os.makedirs(gait_lib_dir, exist_ok=True)

    init_vel = int(gl_config['init_vel'] * 100)

    if gl_config.get('keyword',None):
        keyword = gl_config['keyword']
    else:
        keyword = config_name

    vel_cm = None
    prev_vel_cm = None

    # Get conditioner shift amount (default to 0.0 if not specified)
    conditioner_shift = gl_config.get('conditioner_shift', 0.0)
    if os.path.exists(warmstart_file):
        warmstart_dest = f"{gait_lib_dir}{keyword}_solution_{init_vel}.yaml"
        shutil.copy2(warmstart_file, warmstart_dest)
        print(f"Copied warmstart solution to {warmstart_dest}")

    for i in range(gl_config['num_gaits']):
        opti = TrajectoryOptimizer(robot=robot)

        if is_stair_config:
            # Make a deep copy of the config to avoid modifying the original
            traj_config_copy = copy.deepcopy(traj_config)
            
            # Handle stair configuration - modify stair parameters
            height_change = gl_config['height_change']
            
            if gl_config['height_direction'] == "decrease":
                height_change *= -1
            elif gl_config['height_direction'] != "increase":
                raise NotImplementedError(
                    "Only increase or decrease height direction supported "
                    "for stairs!"
                )

            # Calculate total height change for this iteration
            total_height_change = height_change * i
            
            # Update stair configuration parameters - modify the reference directly
            stair_config = traj_config_copy['stair_config']
         
            # Update step height based on original value plus accumulated change
            original_step_height = traj_config['stair_config']['step_height']
            stair_config['step_height'] = original_step_height + total_height_change
            
            # Check if this is a downstairs configuration
            is_downstair_config = original_step_height < 0
            
            if is_downstair_config:
                # Downstairs configuration: step_height is negative
                # foot_clearance should be positive (clearance above the lower step)
                stair_config['foot_clearance'] = stair_config['step_height']
                # initial_foot_height should be positive (height above the lower step)
                stair_config['initial_foot_height'] = abs(stair_config['step_height'])
                # step_length_z should remain negative (moving down)
                stair_config['step_length_z'] = stair_config['step_height']
            else:
                # Upstairs configuration: step_height is positive
                # foot_clearance should be negative (clearance above the higher step)
                stair_config['foot_clearance'] = -stair_config['step_height']
                # initial_foot_height should be negative (height above the higher step)
                stair_config['initial_foot_height'] = -stair_config['step_height']
                # step_length_z should remain positive (moving up)
                stair_config['step_length_z'] = stair_config['step_height']
            
            # Use step height for naming (in cm)
            step_height_cm = int(stair_config['step_height'] * 100)
            vel_cm = step_height_cm  # Use step height for directory naming
            
            # Recreate hybrid system with updated config
            config_parser = ConfigParser(robot)
            
            # Update the config parser's global config to use our modified config
            config_parser.global_config = traj_config_copy
            
            # Add relabel matrix to the edge configuration if needed
            if ('edges' in traj_config_copy and 
                len(traj_config_copy['edges']) > 0):
                traj_config_copy['edges'][0]['relabel_matrix'] = (
                    robot.get_relabel_matrix().tolist()
                )
            
            # Create hybrid system with updated config
            hybrid_system_list = config_parser.create_hybrid_system_from_config(
                traj_config_copy, 
                relabel_matrix={"impact": robot.get_relabel_matrix()}
            )
            hybrid_system = hybrid_system_list[0]  # Get the first (and only) domain
            
            # Update conditioner if present and shift is non-zero
            if 'conditioner' in traj_config_copy and conditioner_shift != 0.0:
                total_conditioner_shift = conditioner_shift * i
                traj_config_copy['conditioner'] = [
                    c + total_conditioner_shift for c in traj_config_copy['conditioner']
                ]
                print(f"---- Updated conditioner: {traj_config_copy['conditioner']} (shift: {total_conditioner_shift:.4f}) ----")

            # Use the updated config for optimization
            current_config = traj_config_copy
        else:
            # Handle flat ground configuration - modify step length
            current_config = traj_config  # Use original config for flat ground
            # Handle unified constraint changes
            constraint_names = gl_config.get('constraint_names', [])
            change_directions = gl_config.get('change_directions', [])
            change_amounts = gl_config.get('change_amounts', [])
            domains = gl_config.get('domain', [])
            
            # Validate constraint configuration
            if len(constraint_names) != len(change_directions):
                raise ValueError(f"constraint_names length ({len(constraint_names)}) must match change_directions length ({len(change_directions)})")
            if len(constraint_names) != len(change_amounts):
                raise ValueError(f"constraint_names length ({len(constraint_names)}) must match change_amounts length ({len(change_amounts)})")
            if len(constraint_names) != len(domains):
                raise ValueError(f"constraint_names length ({len(constraint_names)}) must match domain length ({len(domains)})")
            
            # TODO: Consider handling varying times for velocity calculation
            # Get the total time of all domains for velocity calculation
            T = 0.0
            for domain_idx in range(len(hybrid_system.domains)):
                # Get the constraint index
                k = 0
                while k < len(traj_config['domains'][domain_idx]['constraints']):
                    if traj_config['domains'][domain_idx]['constraints'][k]['name'] == 'domain_time':
                        break
                    else:
                        k += 1
                T += traj_config['domains'][domain_idx]['constraints'][k]['max_time'][0]
            
            step_len = 0
            vel_change = 0
            
            # Apply changes to each constraint in its specified domain
            for constraint_name, direction, amount, target_domain in zip(constraint_names, change_directions, change_amounts, domains):
                # Find the specific domain for this constraint
                if target_domain not in hybrid_system.domains:
                    raise ValueError(f"Domain '{target_domain}' not found in hybrid system. Available domains: {list(hybrid_system.domains.keys())}")
                
                domain = hybrid_system.domains[target_domain]
                constraint = domain.get_constraint_by_name(constraint_name)
                if constraint is None:
                    raise ValueError(f"Constraint '{constraint_name}' not found in domain '{target_domain}'")
                
                # Calculate the change for this iteration
                change = amount
                
                # Apply constraint change based on direction
                if direction == "decrease":
                    constraint.lower_bound[0] -= change
                    constraint.upper_bound[0] -= change
                    print(f"---- Applied {constraint_name} in {target_domain}: -{change:.4f} (decrease) ----")
                elif direction == "increase":
                    constraint.lower_bound[0] += change
                    constraint.upper_bound[0] += change
                    print(f"---- Applied {constraint_name} in {target_domain}: +{change:.4f} (increase) ----")
                else:
                    raise ValueError(f"Unsupported constraint direction: {direction}. Use 'increase' or 'decrease'")
                
                # If this is a frame distance constraint, track it for velocity calculation
                if constraint_name == "step_length" or constraint_name == "frame_distance":
                    step_len = constraint.upper_bound[0]
                    vel_change = round(amount / T * 100) * (i + 1)
                    if direction == "decrease":
                        vel_change *= -1

            # Compute foot velocity for flat ground
            vel_cm = init_vel + vel_change

            # Update conditioner if present and shift is non-zero
            if 'conditioner' in traj_config and conditioner_shift != 0.0:
                traj_config['conditioner'] = [
                    c + conditioner_shift for c in traj_config['conditioner']
                ]
                print(f"---- Updated conditioner: {traj_config['conditioner']} (shift: {conditioner_shift:.4f}) ----")


        # Warm start with the most recent solve
        if i != 0:
            warm_start = f"{gait_lib_dir}{keyword}_solution_{prev_vel_cm}.yaml"
        else:
            warm_start = warmstart_file

        try:
            sol, cost = opti.solve_with_warm_start_file(hybrid_system, current_config, warm_start)
        except:
            sol, cost = opti.solve(hybrid_system) #opti.solve_with_warm_start_file(hybrid_system, current_config, warm_start)

        # For stair configs, keep using step height for naming (don't recompute vel_cm)
        # For flat ground, compute actual velocity from solution for naming
        # if not is_stair_config:
        #     T = sol['single_support']['S'][0]
            # step_len = domain.get_constraint_by_name(gl_config['length_constraint_name']).upper_bound[0]
            # vel_cm = int((step_len / T) * 100)

        # Export files directly to gait_lib_dir (no result_x subdirectories)
        opti.export_nlp(hybrid_system, f"{gait_lib_dir}{keyword}_nlp_export_{vel_cm}.yaml")
        output_file = f"{gait_lib_dir}{keyword}_solution_{vel_cm}.yaml"
        plot_path = gait_lib_dir
        traj_manager.export_trajectory(sol, hybrid_system, robot, output_file)

        # Store current vel_cm for next iteration's warm start
        prev_vel_cm = vel_cm

        # traj_manager.plot_from_yaml(output_file, plot_path)

        if gl_config['viz'] is True:
            print("Visualizing trajectory...")
            stair_config = traj_config.get('stair_config') if is_stair_config else None
            viz_gait(sol, robot, type=config_type, stair_config=stair_config)

    print(f"All gaits exported to {gait_lib_dir}")

def viz_gait(sol, robot, type, stair_config=None):
    # ----------------------------------- #
    # ---------- Visualization ---------- #
    # ----------------------------------- #

    # Combine all domain trajectories for unified visualization
    combined_trajectory = []
    dt_vec = []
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
        dt = time_value / N
        for i in range(N):
            dt_vec.append(dt)
        total_time += time_value
        print(f"Domain {domain_name}: {N} nodes, dt={dt:.3f}s, domain_time={time_value:.3f}s")

        # Add this domain's trajectory to the combined list
        for i in range(N):
            combined_trajectory.append(domain_data['x'][:, i])

    # Convert to numpy array
    combined_trajectory = np.column_stack(combined_trajectory)
    total_nodes = combined_trajectory.shape[1]

    print(f"\nCombined trajectory: {total_nodes} total nodes, total_time={total_time:.3f}s")

    # Initialize visualizer with first configuration
    robot.display_configuration(combined_trajectory[:robot.nq, 0])

    # Display the combined trajectory
    print("\nDisplaying combined trajectory for all domains...")
    robot.display_trajectory(combined_trajectory, dt_vec)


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
    I = np.eye(R.shape[0], R.shape[1])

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
        config, relabel_matrix={"impact": R, "take_off": I}
    )

    # ----------------------------------------------- #
    # ---------- Setup Gait Library Config ---------- #
    # ----------------------------------------------- #
    gl_config = parse_gait_lib_config(args.gait_library_config)


    # ---------------------------------------------- #
    # ---------- Create Optimizer & Solve ---------- #
    # ---------------------------------------------- #
    print(f"===== Generating Gait Library for {config_name} =====")
    generate_gait_lib(gl_config, config, config_name, config_path, hybrid_system=hybrid_system_list[-1], robot=g1)



if __name__ == "__main__":
    main()