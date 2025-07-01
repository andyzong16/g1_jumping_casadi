import numpy as np
import matplotlib.pyplot as plt
import pinocchio as pin
import yaml
import os


def load_trajectory_from_yaml(yaml_file, robot):
    """Load trajectory data from a solution YAML file.
    
    Args:
        yaml_file: Path to the solution YAML file
        robot: Robot instance with Pinocchio model
        
    Returns:
        traj: Trajectory data (nq x num_nodes)
        dt: Time step
        num_nodes: Number of trajectory nodes
    """
    try:
        with open(yaml_file, 'r') as file:
            data = yaml.safe_load(file)
        
        # Extract trajectory data
        if 'q' in data:
            q_data = data['q']
            
            # Get the number of nodes
            num_nodes = len(q_data)
            
            # Initialize trajectory array
            traj = np.zeros((robot.nq, num_nodes))
            
            # Extract q values for each node
            for i in range(num_nodes):
                node_key = i
                if node_key in q_data:
                    traj[:, i] = q_data[node_key]
                else:
                    print(f"Warning: Node {i} not found in trajectory data")
            
            # Get time step
            dt = data.get('dt', 0.07)  # Default time step
            if 'T' in data:
                # If T is provided, calculate dt from total time and number of nodes
                total_time = data['T'][0] if isinstance(data['T'], list) else data['T']
                dt = total_time / (num_nodes - 1) if num_nodes > 1 else 0.07
            
            print(f"Loaded trajectory from {yaml_file}")
            print(f"  Shape: {traj.shape}")
            print(f"  Time step: {dt:.3f}s")
            print(f"  Duration: {(num_nodes-1)*dt:.3f}s")
            print(f"  Number of nodes: {num_nodes}")
            
            return traj, dt, num_nodes
            
        else:
            print(f"No 'q' data found in {yaml_file}")
            print(f"Available keys: {list(data.keys())}")
            return None, None, None
            
    except Exception as e:
        print(f"Error loading trajectory from {yaml_file}: {e}")
        return None, None, None


def evaluate_frame_positions(robot, traj, frame_names):
    """Evaluate multiple frame positions throughout a trajectory.
    
    Args:
        robot: Robot instance with Pinocchio model
        traj: Trajectory data (nq x num_nodes)
        frame_names: List of frame names to evaluate
        
    Returns:
        frame_data: Dictionary with frame positions for each frame
    """
    frame_data = {}
    
    for frame_name in frame_names:
        try:
            positions, x_positions, z_positions = evaluate_toe_positions(robot, traj, frame_name)
            if positions is not None:
                frame_data[frame_name] = {
                    'positions': positions,
                    'x_positions': x_positions,
                    'z_positions': z_positions
                }
                print(f"Successfully evaluated {frame_name}")
            else:
                print(f"Failed to evaluate {frame_name}")
        except Exception as e:
            print(f"Error evaluating {frame_name}: {e}")
    
    return frame_data


def analyze_solution_file(yaml_file, robot, frame_names=None, 
                         stair_heights=None, save_plots=False, output_dir="."):
    """Complete analysis of a solution file with trajectory plotting.
    
    Args:
        yaml_file: Path to the solution YAML file
        robot: Robot instance with Pinocchio model
        frame_names: List of frame names to analyze (default: common foot frames)
        stair_heights: List of stair height coordinates [(x1, z1), (x2, z2), ...]
        save_plots: Whether to save plots
        output_dir: Directory to save plots
    """
    # Create output directory if it doesn't exist
    if save_plots and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Load trajectory
    traj, dt, num_nodes = load_trajectory_from_yaml(yaml_file, robot)
    
    if traj is None:
        print("Failed to load trajectory")
        return
    
    # Default frame names if not provided
    if frame_names is None:
        frame_names = ["left_toe", "right_toe", "left_heel", "right_heel"]
    
    # Evaluate all frames
    frame_data = evaluate_frame_positions(robot, traj, frame_names)
    
    if not frame_data:
        print("No frames could be evaluated")
        return
    
    # Create comparison plot
    base_filename = os.path.splitext(os.path.basename(yaml_file))[0]
    
    plt.figure(figsize=(12, 8))
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    for i, (frame_name, data) in enumerate(frame_data.items()):
        color = colors[i % len(colors)]
        plt.plot(data['x_positions'], data['z_positions'], color=color, linewidth=2, 
                label=f'{frame_name}')
        plt.scatter(data['x_positions'], data['z_positions'], c=color, s=15, alpha=0.6)
    
    # Add stair boxes if provided
    if stair_heights is not None:
        for i, (x, z) in enumerate(stair_heights):
            # Define stair box dimensions
            stair_width = 0.3  # Width of each stair
            stair_depth = 0.5  # Depth of stair (y-direction, not shown in 2D)
            
            # Calculate stair box coordinates
            x_min = x - stair_width/2
            x_max = x + stair_width/2
            z_min = z - 0.15  # Half height of stair
            z_max = z + 0.0  # Half height of stair
            
            # Draw stair box as rectangle
            from matplotlib.patches import Rectangle
            stair_box = Rectangle((x_min, z_min), stair_width, 0.15, 
                                facecolor='brown', alpha=0.6, edgecolor='black', linewidth=1)
            plt.gca().add_patch(stair_box)
            
            # Add label only for first stair
            if i == 0:
                plt.text(x, z, f'Stair {i+1}', ha='center', va='center', 
                        fontweight='bold', color='white')
    
    plt.xlabel("X Position (m)")
    plt.ylabel("Z Position (m)")
    plt.title(f"Frame Trajectories - {base_filename}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    
    if save_plots:
        plot_filename = os.path.join(output_dir, f"{base_filename}_trajectories.png")
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {plot_filename}")
    
    plt.show()
    
    # Print statistics for each frame
    print(f"\nTrajectory Statistics for {base_filename}:")
    for frame_name, data in frame_data.items():
        x_pos = data['x_positions']
        z_pos = data['z_positions']
        print(f"\n{frame_name}:")
        print(f"  X range: {x_pos.min():.3f} to {x_pos.max():.3f} m")
        print(f"  Z range: {z_pos.min():.3f} to {z_pos.max():.3f} m")
        print(f"  Total distance: {np.sum(np.sqrt(np.diff(x_pos)**2 + np.diff(z_pos)**2)):.3f} m")


def batch_analyze_solutions(solution_dir, robot, frame_names=None, 
                          stair_heights=None, save_plots=True, output_dir="analysis_plots"):
    """Analyze multiple solution files in a directory.
    
    Args:
        solution_dir: Directory containing solution YAML files
        robot: Robot instance with Pinocchio model
        frame_names: List of frame names to analyze
        stair_heights: List of stair height coordinates
        save_plots: Whether to save plots
        output_dir: Directory to save plots
    """
    # Create output directory if it doesn't exist
    if save_plots and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Find all YAML files in the directory
    yaml_files = [f for f in os.listdir(solution_dir) if f.endswith('.yaml') or f.endswith('.yml')]
    
    if not yaml_files:
        print(f"No YAML files found in {solution_dir}")
        return
    
    print(f"Found {len(yaml_files)} solution files to analyze")
    
    for yaml_file in yaml_files:
        file_path = os.path.join(solution_dir, yaml_file)
        print(f"\n{'='*50}")
        print(f"Analyzing {yaml_file}")
        print(f"{'='*50}")
        
        try:
            analyze_solution_file(file_path, robot, frame_names, stair_heights, save_plots, output_dir)
        except Exception as e:
            print(f"Error analyzing {yaml_file}: {e}")


def evaluate_toe_positions(robot, traj, toe_frame_name="toe_frame"):
    """Evaluate toe frame positions throughout a trajectory.
    
    Args:
        robot: Robot instance with Pinocchio model
        traj: Trajectory data (nq x num_nodes)
        toe_frame_name: Name of the toe frame to evaluate
        
    Returns:
        positions: Array of toe positions (3 x num_nodes)
        x_positions: Array of x coordinates
        z_positions: Array of z coordinates
    """
    try:
        # Get frame ID
        frame_id = robot.get_frame_id(toe_frame_name)
        
        # Initialize arrays
        num_nodes = traj.shape[1]
        positions = np.zeros((3, num_nodes))
        
        # Evaluate position at each trajectory node
        for i in range(num_nodes):
            q = traj[:robot.nq, i]
            
            # Update robot data
            pin.forwardKinematics(robot.model, robot.data, q)
            pin.framesForwardKinematics(robot.model, robot.data, q)
            
            # Get toe frame position
            toe_pos = robot.data.oMf[frame_id].translation
            positions[:, i] = toe_pos
        
        # Extract x and z coordinates
        x_positions = positions[0, :]
        z_positions = positions[2, :]
        
        return positions, x_positions, z_positions
        
    except Exception as e:
        print(f"Error evaluating toe positions: {e}")
        return None, None, None


def plot_toe_trajectory(x_positions, z_positions, title="Toe Trajectory", 
                       xlabel="X Position (m)", ylabel="Z Position (m)",
                       show_stairs=True, stair_heights=None):
    """Plot toe z position over x position.
    
    Args:
        x_positions: Array of x coordinates
        z_positions: Array of z coordinates
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        show_stairs: Whether to overlay stair heights
        stair_heights: List of stair height coordinates [(x1, z1), (x2, z2), ...]
    """
    plt.figure(figsize=(10, 6))
    
    # Plot toe trajectory
    plt.plot(x_positions, z_positions, 'b-', linewidth=2, label='Toe Trajectory')
    plt.scatter(x_positions, z_positions, c='red', s=20, alpha=0.6, label='Trajectory Points')
    
    # Add stair boxes if provided
    if show_stairs and stair_heights is not None:
        for i, (x, z) in enumerate(stair_heights):
            # Define stair box dimensions
            stair_width = 0.3  # Width of each stair
            stair_depth = 0.5  # Depth of stair (y-direction, not shown in 2D)
            
            # Calculate stair box coordinates
            x_min = x - stair_width/2
            x_max = x + stair_width/2
            z_min = z - 0.075  # Half height of stair
            z_max = z + 0.075  # Half height of stair
            
            # Draw stair box as rectangle
            from matplotlib.patches import Rectangle
            stair_box = Rectangle((x_min, z_min), stair_width, 0.15, 
                                facecolor='brown', alpha=0.6, edgecolor='black', linewidth=1)
            plt.gca().add_patch(stair_box)
            
            # Add label only for first stair
            if i == 0:
                plt.text(x, z, f'Stair {i+1}', ha='center', va='center', 
                        fontweight='bold', color='white')
    
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    plt.show()


def analyze_toe_trajectory(robot, traj, toe_frame_name="toe_frame", 
                          stair_heights=None, save_plot=False, filename="toe_trajectory.png"):
    """Complete analysis of toe trajectory with plotting.
    
    Args:
        robot: Robot instance with Pinocchio model
        traj: Trajectory data (nq x num_nodes)
        toe_frame_name: Name of the toe frame to evaluate
        stair_heights: List of stair height coordinates [(x1, z1), (x2, z2), ...]
        save_plot: Whether to save the plot
        filename: Output filename for the plot
    """
    # Evaluate toe positions
    positions, x_positions, z_positions = evaluate_toe_positions(robot, traj, toe_frame_name)
    
    if positions is None:
        print("Failed to evaluate toe positions")
        return
    
    # Print trajectory statistics
    print(f"Toe Trajectory Analysis for {toe_frame_name}:")
    print(f"  X range: {x_positions.min():.3f} to {x_positions.max():.3f} m")
    print(f"  Z range: {z_positions.min():.3f} to {z_positions.max():.3f} m")
    print(f"  Total distance: {np.sum(np.sqrt(np.diff(x_positions)**2 + np.diff(z_positions)**2)):.3f} m")
    
    # Plot the trajectory
    plot_toe_trajectory(x_positions, z_positions, 
                       title=f"Toe Trajectory - {toe_frame_name}",
                       stair_heights=stair_heights)
    
    if save_plot:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filename}")


def compare_toe_trajectories(robot, traj, toe_frames=["left_toe"], 
                           stair_heights=None, save_plot=True, filename="toe_comparison.png"):
    """Compare trajectories of multiple toe frames.
    
    Args:
        robot: Robot instance with Pinocchio model
        traj: Trajectory data (nq x num_nodes)
        toe_frames: List of toe frame names to compare
        stair_heights: List of stair height coordinates
        save_plot: Whether to save the plot
        filename: Output filename for the plot
    """
    plt.figure(figsize=(12, 8))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for i, toe_frame in enumerate(toe_frames):
        try:
            positions, x_positions, z_positions = evaluate_toe_positions(robot, traj, toe_frame)
            
            if positions is not None:
                color = colors[i % len(colors)]
                plt.plot(x_positions, z_positions, color=color, linewidth=2, 
                        label=f'{toe_frame}')
                plt.scatter(x_positions, z_positions, c=color, s=15, alpha=0.6)
            else:
                print(f"Could not evaluate {toe_frame}")
                
        except Exception as e:
            print(f"Error evaluating {toe_frame}: {e}")
    
    # Add stair boxes if provided
    if stair_heights is not None:
        for i, (x, z) in enumerate(stair_heights):
            # Define stair box dimensions
            stair_width = 0.3  # Width of each stair
            stair_depth = 0.5  # Depth of stair (y-direction, not shown in 2D)
            
            # Calculate stair box coordinates
            x_min = x - stair_width/2
            x_max = x + stair_width/2
            z_min = z - 0.075  # Half height of stair
            z_max = z + 0.075  # Half height of stair
            
            # Draw stair box as rectangle
            from matplotlib.patches import Rectangle
            stair_box = Rectangle((x_min, z_min), stair_width, 0.15, 
                                facecolor='brown', alpha=0.6, edgecolor='black', linewidth=1)
            plt.gca().add_patch(stair_box)
            
            # Add label only for first stair
            if i == 0:
                plt.text(x, z, f'Stair {i+1}', ha='center', va='center', 
                        fontweight='bold', color='white')
    
    plt.xlabel("X Position (m)")
    plt.ylabel("Z Position (m)")
    plt.title("Toe Trajectory Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    plt.show()
    
    if save_plot:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {filename}") 

if __name__ == "__main__":
    from robot import Robot
    import os
    
    # Get the current directory and construct the path to results
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    yaml_file = os.path.join(project_root, "results", "stair_config_solution.yaml") #"g1_solution.yaml")
    
    robot = Robot(urdf_path="rsc/g1/g1_21j.urdf", mesh_dir="rsc/g1")
    
    # Check if file exists
    if not os.path.exists(yaml_file):
        print(f"File not found: {yaml_file}")
        print("Available files in results directory:")
        results_dir = os.path.join(project_root, "results")
        if os.path.exists(results_dir):
            for file in os.listdir(results_dir):
                if file.endswith('.yaml') or file.endswith('.yml'):
                    print(f"  - {file}")
    else:
        analyze_solution_file(
            yaml_file, 
            robot,
            frame_names=["left_toe", "right_toe", "left_heel", "right_heel"],
            stair_heights=[(-0.3, -0.15), (0.0, 0.0), (0.3, 0.15)],
            save_plots=True,
            output_dir="analysis_results"
        )