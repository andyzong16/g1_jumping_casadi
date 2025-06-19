import numpy as np
import matplotlib.pyplot as plt
from typing import Dict
import os


class TrajectoryPlotter:
    """Class for plotting robot trajectories and states."""
    
    def __init__(self, robot):
        """Initialize the plotter with a robot instance."""
        self.robot = robot
        self.joint_names = robot.model.names[1:]  # Skip the universe joint
        self.is_planar = getattr(robot, 'planar', False)
        # Get actuated joint names (excluding floating base)
        base_dof = 4 if self.is_planar else 6
        self.actuated_joint_names = self.joint_names[base_dof:]
        print("Joint names:", self.joint_names)
        print("Actuated joint names:", self.actuated_joint_names)
        
    def _get_state_label(self, idx):
        """Get the label for a state variable."""
        if self.is_planar:
            if idx == 0:
                return 'base_x'
            elif idx == 1:
                return 'base_z'
            elif idx == 2:
                return 'base_sin_theta'
            elif idx == 3:
                return 'base_cos_theta'
            else:
                return self.joint_names[idx - 4]  # Offset by 4 for planar base
        else:
            if idx < 6:  # 3D base has 6 DOF
                base_labels = [
                    'base_x', 'base_y', 'base_z',
                    'base_roll', 'base_pitch', 'base_yaw'
                ]
                return base_labels[idx]
            else:
                return self.joint_names[idx - 6]  # Offset by 6 for 3D base
        
    def plot_trajectory(self, solution: Dict, show: bool = True, 
                       save_path: str = "trajectory_plots.png"):
        """Plot the complete trajectory including states and inputs.
        
        Args:
            solution: Dictionary containing trajectory data for each domain
            show: Whether to display the plot immediately
            save_path: Path where to save the plot. If None, plot won't be saved
        """
        # Create figure with 3 subplots in a 2x2 grid
        # The input plot will span two columns at the bottom
        fig = plt.figure(figsize=(15, 10))
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
        
        # Create subplots
        ax1 = fig.add_subplot(gs[0, 0])  # Position plot
        ax2 = fig.add_subplot(gs[0, 1])  # Velocity plot
        ax3 = fig.add_subplot(gs[1, :])  # Input plot (spans both columns)
        
        # Plot each domain
        for domain_name, domain_data in solution.items():
            x = domain_data['x']  # State trajectory
            u = domain_data['u']  # Input trajectory
            print(f"Input shape: {u.shape}, "
                  f"Num actuated joints: {len(self.actuated_joint_names)}")
            time = np.linspace(0, domain_data['S'], x.shape[1])
            time_u = np.linspace(0, domain_data['S'], u.shape[1])
            
            # Plot joint positions
            for i in range(self.robot.nq):
                label = self._get_state_label(i)
                ax1.plot(time, x[i, :], label=label)
            ax1.set_ylabel('Joint Positions')
            ax1.set_title('Joint Positions')
            ax1.grid(True)
            ax1.legend()
            
            # Plot joint velocities
            for i in range(self.robot.nq, self.robot.nq + self.robot.nv):
                pos_idx = i - self.robot.nq
                label = f'{self._get_state_label(pos_idx)} vel'
                ax2.plot(time, x[i, :], label=label)
            ax2.set_ylabel('Joint Velocities')
            ax2.set_title('Joint Velocities')
            ax2.grid(True)
            ax2.legend()
            
            # Plot control inputs - use actuated joint names directly
            for i in range(min(u.shape[0], len(self.actuated_joint_names))):
                label = self.actuated_joint_names[i]
                ax3.plot(time_u, u[i, :], label=label)
            ax3.set_xlabel('Time (s)')
            ax3.set_ylabel('Control Input')
            ax3.set_title('Control Inputs')
            ax3.grid(True)
            ax3.legend()
        
        plt.tight_layout()
        
        # Save the plot first
        if save_path:
            try:
                # Create directory if it doesn't exist
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Plots saved to: {save_path}")
            except Exception as e:
                print(f"Warning: Could not save plot to {save_path}: {e}")
                # Try saving to current directory
                try:
                    plt.savefig("trajectory_plots.png", dpi=300, bbox_inches='tight')
                    print("Plots saved to: trajectory_plots.png")
                except Exception as e2:
                    print(f"Error saving plot: {e2}")
        
        # Show the plot if requested
        if show:
            try:
                plt.show()
            except Exception as e:
                print(f"Warning: Could not display plot: {e}")
                print("Plot was saved to file instead.")
            
    def plot_state_trajectory(self, solution: Dict, show: bool = True):
        """Plot states (deprecated, use plot_trajectory instead)."""
        print("Warning: plot_state_trajectory is deprecated, "
              "use plot_trajectory instead")
        self.plot_trajectory(solution, show=False)
        if show:
            plt.show()
            
    def plot_input_trajectory(self, solution: Dict, show: bool = True):
        """Plot inputs (deprecated, use plot_trajectory instead)."""
        print("Warning: plot_input_trajectory is deprecated, "
              "use plot_trajectory instead")
        self.plot_trajectory(solution, show=False)
        if show:
            plt.show() 