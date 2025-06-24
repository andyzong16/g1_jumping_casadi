from typing import Dict
import numpy as np
import yaml
import matplotlib.pyplot as plt
from src.plotter import TrajectoryPlotter
from test_dynamics import index_key


class TrajectoryManager:
    """Class to handle trajectory data export and visualization."""
    
    def __init__(self, robot):
        """Initialize the trajectory manager.
        
        Args:
            robot: Robot instance containing model information
        """
        self.robot = robot
        self.plotter = TrajectoryPlotter(robot)
    
    def export_trajectory(self, sol, hybrid_system, filename="trajectory.yaml"):
        """Export trajectory data to a YAML file.
        
        Args:
            sol: Dictionary containing solution data from optimizer
            filename: Output YAML filename
            domain_info: Dictionary containing domain information (optional)
                        If provided, should contain contact_frames for each domain
        """
        def write_trajectory_data(f, data, prefix=""):
            """Write trajectory data as a YAML block with proper formatting."""
            for row in data:
                row_str = "  " + prefix + "  ".join(f"{x:8.6f}" for x in row)
                f.write(row_str.rstrip() + "\n")
        
        with open(filename, "w") as f:
            for domain_name, domain_data in sol.items():
                nq = self.robot.model.nq
                
                # Get state trajectories
                x_traj = domain_data['x']
                u_traj = domain_data['u'].T  # Input trajectories
                S = domain_data['S']

                # Go through the index key
                index_key = hybrid_system.domains[domain_name].index_key
                vars : Dict[str, np.ndarray] = {}
                vars["q"] = x_traj[index_key["q"][0]:index_key["q"][1], :].T  # Position trajectories
                vars["v"] = x_traj[index_key["v"][0]:index_key["v"][1], :].T # Velocity trajectories
                vars["u"] = u_traj[index_key["u"][0]:index_key["u"][1]]

                for key, value in index_key.items():
                    vars[key] = u_traj[value[0]:value[1]] if key in hybrid_system.domains[domain_name] else S[value[0]:value[1]]

                # Get contact frame information if available
                contact_frames = hybrid_system.domains[domain_name].contact_frames
                
                # Write header and time
                f.write(f"{domain_name}:\n")
                
                # Extract time from auxiliary variables
                S = domain_data['S']
                if isinstance(S, (list, np.ndarray)) and len(S) > 0:
                    # S is now an array, first element is time T
                    time_value = float(S[0])
                else:
                    # Fallback for old format where S was just time
                    time_value = float(S)
                
                f.write(f"  time: {time_value}\n")
                
                # Export Bezier coefficients if present
                if isinstance(S, (list, np.ndarray)) and len(S) > 1:
                    # Check if we have Bezier coefficients (after time variable)
                    f.write("  bezier_coefficients:\n")
                    
                    # Get joint names for labeling
                    actuated_joint_names = self.robot.model.names[2:]
                    
                    # Extract Bezier coefficients (skip first element which is time)
                    bezier_coeffs = S[1:]
                    
                    # Assuming 5-degree Bezier polynomials (6 coefficients per joint)
                    bezier_degree = 5
                    n_coeffs_per_joint = bezier_degree + 1
                    n_joints = len(bezier_coeffs) // n_coeffs_per_joint
                    
                    for i in range(n_joints):
                        joint_name = actuated_joint_names[i] if i < len(actuated_joint_names) else f"joint_{i}"
                        start_idx = i * n_coeffs_per_joint
                        end_idx = start_idx + n_coeffs_per_joint
                        joint_coeffs = bezier_coeffs[start_idx:end_idx]
                        
                        f.write(f"    {joint_name}:\n")
                        f.write("      coefficients: [")
                        coeff_str = ", ".join(f"{c:.6f}" for c in joint_coeffs)
                        f.write(coeff_str)
                        f.write("]\n")
                
                # Write position trajectories
                f.write("  q:\n")
                f.write("    base_x:\n")
                write_trajectory_data(f, vars["q"][:, 0:1], "    ")
                f.write("    base_z:\n")
                write_trajectory_data(f, vars["q"][:, 1:2], "    ")
                f.write("    base_theta:\n")
                # Convert sin/cos to angle
                theta = np.arctan2(vars["q"][:, 2], vars["q"][:, 3])
                write_trajectory_data(f, theta.reshape(-1, 1), "    ")
                # Write joint positions
                # Skip floating base (index 0) and fixed joint (index 1)
                actuated_joint_names = self.robot.model.names[2:]
                for i, name in enumerate(actuated_joint_names):
                    f.write(f"    {name}:\n")
                    write_trajectory_data(f, vars["q"][:, i+4:i+5], "    ")
                # TODO: Add else

                # Write velocity trajectories
                f.write("  v:\n")
                f.write("    base_dx:\n")
                write_trajectory_data(f, vars["v"][:, 0:1], "    ")
                f.write("    base_dz:\n")
                write_trajectory_data(f, vars["v"][:, 1:2], "    ")
                f.write("    base_dtheta:\n")
                write_trajectory_data(f, vars["v"][:, 2:3], "    ")
                # Write joint velocities (skip base joints)
                # Skip floating base (index 0) and fixed joint (index 1)
                actuated_joint_names = self.robot.model.names[2:]
                for i, name in enumerate(actuated_joint_names):
                    f.write(f"    {name}_dot:\n")
                    write_trajectory_data(f, vars["v"][:, i+3:i+4], "    ")
                
                # Write control inputs (torques)
                f.write("  u:\n")
                # Skip floating base (index 0) and fixed joint (index 1)
                actuated_joint_names = self.robot.model.names[2:]
                for i, name in enumerate(actuated_joint_names):
                    f.write(f"    {name}_tau:\n")
                    write_trajectory_data(f, u_traj[:, i:i+1], "    ")
                
                # Write contact forces if present
                if contact_frames:
                    f.write("  contact_forces:\n")
                    nj_act = len(actuated_joint_names)
                    for i, frame_name in enumerate(contact_frames):
                        # Contact forces start after torques
                        force_start_idx = nj_act + i * 3
                        force_end_idx = force_start_idx + 3
                        f.write(f"    {frame_name}:\n")
                        f.write("      fx:\n")
                        write_trajectory_data(f, u_traj[:, force_start_idx:force_start_idx+1], "      ")
                        f.write("      fy:\n")
                        write_trajectory_data(f, u_traj[:, force_start_idx+1:force_start_idx+2], "      ")
                        f.write("      fz:\n")
                        write_trajectory_data(f, u_traj[:, force_start_idx+2:force_start_idx+3], "      ")
    
    def load_trajectory(self, filename):
        """Load trajectory data from a YAML file.
        
        Args:
            filename: Input YAML filename
            
        Returns:
            Dictionary containing loaded trajectory data in the same format as optimizer output
        """
        with open(filename, 'r') as f:
            yaml_data = yaml.safe_load(f)
        
        # Convert the YAML data back to the optimizer's solution format
        sol = {}
        for domain_name, domain_data in yaml_data.items():
            # Get number of timesteps from any trajectory array
            n_steps = len(next(iter(domain_data['q'].values())))
            
            # Initialize state and input arrays
            if self.robot.planar:
                x = np.zeros((2 * self.robot.model.nv, n_steps))  # States (q and v)
                u = np.zeros((len(self.robot.model.names[2:]), n_steps))  # Controls
                
                # Fill in positions
                # Base states
                x[0, :] = np.array([float(x) for x in domain_data['q']['base_x']])
                x[1, :] = np.array([float(x) for x in domain_data['q']['base_z']])
                theta = np.array([float(x) for x in domain_data['q']['base_theta']])
                x[2, :] = np.sin(theta)  # Convert back to sin/cos representation
                x[3, :] = np.cos(theta)
                
                # Joint positions
                actuated_joint_names = self.robot.model.names[2:]
                for i, name in enumerate(actuated_joint_names):
                    x[i+4, :] = np.array([float(x) for x in domain_data['q'][name]])
                
                # Fill in velocities
                # Base velocities
                x[self.robot.model.nv + 0, :] = np.array([float(x) for x in domain_data['v']['base_dx']])
                x[self.robot.model.nv + 1, :] = np.array([float(x) for x in domain_data['v']['base_dz']])
                x[self.robot.model.nv + 2, :] = np.array([float(x) for x in domain_data['v']['base_dtheta']])
                
                # Joint velocities
                for i, name in enumerate(actuated_joint_names):
                    x[self.robot.model.nv + i + 3, :] = np.array([float(x) for x in domain_data['v'][f"{name}_dot"]])
                
                # Fill in controls
                for i, name in enumerate(actuated_joint_names):
                    u[i, :] = np.array([float(x) for x in domain_data['u'][f"{name}_tau"]])
            
            sol[domain_name] = {
                'x': x,
                'u': u,
                'S': float(domain_data['time'])
            }
        
        return sol
    
    def visualize_trajectory(self, sol=None, filename=None, save_path="trajectory_plots.png"):
        """Visualize the trajectory using plots and 3D visualization.
        
        Args:
            sol: Dictionary containing solution data from optimizer (optional)
            filename: YAML file containing trajectory data (optional)
            save_path: Path where to save the plots
            
        Note: Either filename or sol must be provided
        """
        # Handle the case where sol is passed as the first positional argument
        if sol is not None and isinstance(sol, str):
            # If sol is actually a filename string, swap the arguments
            filename = sol
            sol = None
        
        if filename is not None:
            sol = self.load_trajectory(filename)
        elif sol is None:
            raise ValueError("Either filename or sol must be provided")
        
        # Create plots
        self.plotter.plot_trajectory(sol, show=True, save_path=save_path)
        
        
    
    def plot_from_yaml(self, filename):
        """Plot trajectory data directly from YAML file structure.
        
        Args:
            filename: Path to YAML file containing trajectory data
        """
        with open(filename, 'r') as f:
            data = yaml.safe_load(f)
        
        for domain_name, domain_data in data.items():
            # Create figure with 3 subplots
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))
            fig.suptitle(f'Trajectory Data - {domain_name}')
            
            # Get time vector
            n_steps = len(next(iter(domain_data['q'].values())))
            time = np.linspace(0, domain_data['time'], n_steps)
            
            # Plot positions
            ax1.set_title('Positions')
            for name, values in domain_data['q'].items():
                values = np.array([float(v) for v in values])
                ax1.plot(time, values, label=name)
            ax1.grid(True)
            ax1.legend()
            ax1.set_xlabel('Time (s)')
            ax1.set_ylabel('Position')
            
            # Plot velocities
            ax2.set_title('Velocities')
            for name, values in domain_data['v'].items():
                values = np.array([float(v) for v in values])
                ax2.plot(time, values, label=name)
            ax2.grid(True)
            ax2.legend()
            ax2.set_xlabel('Time (s)')
            ax2.set_ylabel('Velocity')
            
            # Plot control inputs
            ax3.set_title('Control Inputs')
            for name, values in domain_data['u'].items():
                values = np.array([float(v) for v in values])
                ax3.plot(time, values, label=name)
            ax3.grid(True)
            ax3.legend()
            ax3.set_xlabel('Time (s)')
            ax3.set_ylabel('Torque')
            
            plt.tight_layout()
            plt.show()
    
    def visualize_3d(self, filename=None, sol=None):
        """Visualize the trajectory in 3D.
        
        Args:
            filename: Path to YAML file (optional)
            sol: Solution dictionary from optimizer (optional)
        """
        if filename is not None:
            # Load and convert YAML data for 3D visualization
            with open(filename, 'r') as f:
                data = yaml.safe_load(f)
            
            for domain_name, domain_data in data.items():
                # Get number of timesteps
                n_steps = len(next(iter(domain_data['q'].values())))
                dt = domain_data['time'] / n_steps
                
                # Reconstruct state vector for visualization
                x = np.zeros((2 * self.robot.model.nv, n_steps))
                
                # Fill positions
                x[0, :] = domain_data['q']['base_x']
                x[1, :] = domain_data['q']['base_z']
                theta = domain_data['q']['base_theta']
                x[2, :] = np.sin(theta)
                x[3, :] = np.cos(theta)
                
                # Fill joint positions
                actuated_joint_names = self.robot.model.names[2:]
                for i, name in enumerate(actuated_joint_names):
                    x[i+4, :] = domain_data['q'][name]
                
                # Fill velocities (needed for visualization)
                x[self.robot.model.nv:, :] = 0  # Zero velocities for viz
                
                # Display trajectory
                self.robot.display_trajectory(x, dt)
        
        elif sol is not None:
            # Use optimizer solution directly
            for domain_name, domain_data in sol.items():
                N = domain_data['x'].shape[1]
                dt = domain_data['S']/N
                self.robot.display_trajectory(domain_data['x'], dt)
        else:
            raise ValueError("Either filename or sol must be provided") 