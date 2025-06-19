import numpy as np
import yaml
from src.plotter import TrajectoryPlotter


class TrajectoryManager:
    """Class to handle trajectory data export and visualization."""
    
    def __init__(self, robot):
        """Initialize the trajectory manager.
        
        Args:
            robot: Robot instance containing model information
        """
        self.robot = robot
        self.plotter = TrajectoryPlotter(robot)
    
    def export_trajectory(self, sol, filename="trajectory.yaml"):
        """Export trajectory data to a YAML file.
        
        Args:
            sol: Dictionary containing solution data from optimizer
            filename: Output YAML filename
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
                q_traj = x_traj[:nq, :].T  # Position trajectories
                v_traj = x_traj[nq:, :].T  # Velocity trajectories
                u_traj = domain_data['u'].T  # Input trajectories
                
                # Write header and time
                f.write(f"{domain_name}:\n")
                f.write(f"  time: {float(domain_data['S'])}\n")
                
                # Write position trajectories
                f.write("  q:\n")
                if self.robot.planar:
                    f.write("    base_x:\n")
                    write_trajectory_data(f, q_traj[:, 0:1], "    ")
                    f.write("    base_z:\n")
                    write_trajectory_data(f, q_traj[:, 1:2], "    ")
                    f.write("    base_theta:\n")
                    # Convert sin/cos to angle
                    theta = np.arctan2(q_traj[:, 2], q_traj[:, 3])
                    write_trajectory_data(f, theta.reshape(-1, 1), "    ")
                    # Write joint positions
                    # Skip floating base (index 0) and fixed joint (index 1)
                    actuated_joint_names = self.robot.model.names[2:]
                    for i, name in enumerate(actuated_joint_names):
                        f.write(f"    {name}:\n")
                        write_trajectory_data(f, q_traj[:, i+4:i+5], "    ")
                
                # Write velocity trajectories
                f.write("  v:\n")
                if self.robot.planar:
                    f.write("    base_dx:\n")
                    write_trajectory_data(f, v_traj[:, 0:1], "    ")
                    f.write("    base_dz:\n")
                    write_trajectory_data(f, v_traj[:, 1:2], "    ")
                    f.write("    base_dtheta:\n")
                    write_trajectory_data(f, v_traj[:, 2:3], "    ")
                    # Write joint velocities (skip base joints)
                    # Skip floating base (index 0) and fixed joint (index 1)
                    actuated_joint_names = self.robot.model.names[2:]
                    for i, name in enumerate(actuated_joint_names):
                        f.write(f"    {name}_dot:\n")
                        write_trajectory_data(f, v_traj[:, i+3:i+4], "    ")
                
                # Write control inputs
                f.write("  u:\n")
                # Skip floating base (index 0) and fixed joint (index 1)
                actuated_joint_names = self.robot.model.names[2:]
                for i, name in enumerate(actuated_joint_names):
                    f.write(f"    {name}_tau:\n")
                    write_trajectory_data(f, u_traj[:, i:i+1], "    ")
    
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
    
    def visualize_trajectory(self, filename=None, sol=None):
        """Visualize the trajectory using plots and 3D visualization.
        
        Args:
            filename: YAML file containing trajectory data (optional)
            sol: Dictionary containing solution data from optimizer (optional)
            
        Note: Either filename or sol must be provided
        """
        if filename is not None:
            sol = self.load_trajectory(filename)
        elif sol is None:
            raise ValueError("Either filename or sol must be provided")
        
        # Create plots
        self.plotter.plot_trajectory(sol)
        
        # 3D visualization for each domain
        for domain_name, domain_data in sol.items():
            N = domain_data['x'].shape[1]
            dt = domain_data['S']/N
            self.robot.display_trajectory(domain_data['x'], dt) 