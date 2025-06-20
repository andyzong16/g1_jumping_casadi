import numpy as np
import matplotlib.pyplot as plt
from typing import Dict
import os


class TrajectoryPlotter:
    """Class for plotting robot trajectories and states."""
    
    def __init__(self, robot):
        """Initialize the plotter with a robot instance."""
        self.robot = robot
        # Extract joint names from Pinocchio model using a loop
        all_names = []
        for i in range(len(robot.model.names)):
            all_names.append(robot.model.names[i])
        # Skip the first two joints (universe and planar_base)
        self.joint_names = all_names[2:]
        self.is_planar = getattr(robot, 'planar', False)
        # Get actuated joint names (all remaining joints are actuated)
        self.actuated_joint_names = self.joint_names
        print("Joint names (excluding universe and planar_base):", self.joint_names)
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
            if idx < 7:  # 3D base has 6 DOF
                base_labels = [
                    'base_x', 'base_y', 'base_z',
                    'base_qw', 'base_qx', 'base_qy', 'base_qz'
                ]
                return base_labels[idx]
            else:
                return self.joint_names[idx - 7]  # Offset by 6 for 3D base
        
    def plot_trajectory(self, solution: Dict, show: bool = True,
                       save_path: str = "trajectory_plots.png"):
        """Plot the complete trajectory including states and inputs.
        
        Args:
            solution: Dictionary containing trajectory data for each domain
            show: Whether to display the plot immediately
            save_path: Path where to save the plot. If None, plot won't be saved
        """
        for domain_name, domain_data in solution.items():
            x = domain_data['x']  # State trajectory
            u = domain_data['u']  # Input trajectory
            print(f"Input shape: {u.shape}, "
                  f"Num actuated joints: {len(self.actuated_joint_names)}")
            time = np.linspace(0, domain_data['S'], x.shape[1])
            time_u = np.linspace(0, domain_data['S'], u.shape[1])
            
            # Calculate number of subplots needed
            n_positions = self.robot.nq
            n_velocities = self.robot.nv
            n_torques = len(self.actuated_joint_names)
            nj_act = len(self.actuated_joint_names)
            n_forces = (u.shape[0] - nj_act) //3 if u.shape[0] > nj_act else 0
            
            # Figure 1: Positions (q) with subplots for each joint
            if self.robot.planar:
                force_dof = 2
            else:
                force_dof = 3
            fig1, axes1 = plt.subplots(n_positions, 1, figsize=(12, force_dof*n_positions))
            fig1.suptitle(f'Joint Positions (q) - {domain_name}', fontsize=16)
            if n_positions == 1:
                axes1 = [axes1]
            
            for i in range(n_positions):
                label = self._get_state_label(i)
                axes1[i].plot(time, x[i, :], 'b-', linewidth=2)
                axes1[i].set_title(f'Position: {label}')
                axes1[i].set_ylabel('Position (rad)')
                axes1[i].grid(True)
                if i == n_positions - 1:  # Only bottom subplot gets x-label
                    axes1[i].set_xlabel('Time (s)')
            
            # Figure 2: Velocities (v) with subplots for each joint
            fig2, axes2 = plt.subplots(n_velocities, 1, figsize=(12, 3*n_velocities))
            fig2.suptitle(f'Joint Velocities (v) - {domain_name}', fontsize=16)
            if n_velocities == 1:
                axes2 = [axes2]
            
            for i in range(n_velocities):
                pos_idx = i
                label = self._get_state_label(pos_idx)
                axes2[i].plot(time, x[self.robot.nq + i, :], 'r-', linewidth=2)
                axes2[i].set_title(f'Velocity: {label}')
                axes2[i].set_ylabel('Velocity (rad/s)')
                axes2[i].grid(True)
                if i == n_velocities - 1:  # Only bottom subplot gets x-label
                    axes2[i].set_xlabel('Time (s)')
            
            # Figure 3: Torques (u) with subplots for each joint
            fig3, axes3 = plt.subplots(n_torques, 1, figsize=(12, 3*n_torques))
            fig3.suptitle(f'Control Torques (u) - {domain_name}', fontsize=16)
            if n_torques == 1:
                axes3 = [axes3]
            
            for i in range(n_torques):
                if i < len(self.actuated_joint_names):
                    label = self.actuated_joint_names[i]
                    axes3[i].plot(time_u, u[i, :], 'g-', linewidth=2)
                    axes3[i].set_title(f'Torque: {label}')
                    axes3[i].set_ylabel('Torque (Nm)')
                    axes3[i].grid(True)
                    if i == n_torques - 1:  # Only bottom subplot gets x-label
                        axes3[i].set_xlabel('Time (s)')
            
            # Figure 4: Contact Forces with subplots for each contact frame
            if n_forces > 0:
                fig4, axes4 = plt.subplots(n_forces, 1, figsize=(12, 3*n_forces))
                fig4.suptitle(f'Contact Forces - {domain_name}', fontsize=16)
                if n_forces == 1:
                    axes4 = [axes4]
                
                for i in range(n_forces):
                    force_start_idx = nj_act + i * 3
                    axes4[i].plot(time_u, u[force_start_idx, :], 
                                 label='x', linestyle='-', color='purple')
                    axes4[i].plot(time_u, u[force_start_idx+1, :], 
                                 label='y', linestyle='--', color='orange')
                    axes4[i].plot(time_u, u[force_start_idx+2, :], 
                                 label='z', linestyle=':', color='brown')
                    axes4[i].set_title(f'Contact Force {i+1}')
                    axes4[i].set_ylabel('Force (N)')
                    axes4[i].grid(True)
                    axes4[i].legend()
                    if i == n_forces - 1:  # Only bottom subplot gets x-label
                        axes4[i].set_xlabel('Time (s)')
            
            plt.tight_layout()
            
            # Save the plots if path is provided
            if save_path:
                try:
                    # Create directory if it doesn't exist
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    
                    # Save each figure separately
                    base_path = save_path.replace('.png', '')
                    fig1.savefig(f"{base_path}_positions.png", dpi=300, 
                               bbox_inches='tight')
                    fig2.savefig(f"{base_path}_velocities.png", dpi=300, 
                               bbox_inches='tight')
                    fig3.savefig(f"{base_path}_torques.png", dpi=300, 
                               bbox_inches='tight')
                    if n_forces > 0:
                        fig4.savefig(f"{base_path}_forces.png", dpi=300, 
                                   bbox_inches='tight')
                    
                    print(f"Plots saved to: {base_path}_*.png")
                except Exception as e:
                    print(f"Could not save plots to {save_path}: {e}")
                    # Try saving to current directory
                    try:
                        fig1.savefig("trajectory_positions.png", dpi=300, 
                                   bbox_inches='tight')
                        fig2.savefig("trajectory_velocities.png", dpi=300, 
                                   bbox_inches='tight')
                        fig3.savefig("trajectory_torques.png", dpi=300, 
                                   bbox_inches='tight')
                        if n_forces > 0:
                            fig4.savefig("trajectory_forces.png", dpi=300, 
                                       bbox_inches='tight')
                        print("Plots saved to: trajectory_*.png")
                    except Exception as e2:
                        print(f"Could not save plots: {e2}")
            
            if show:
                try:
                    plt.show()
                except Exception as e:
                    print(f"Could not display plots: {e}")
                    print("Plots saved to file instead.")
            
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