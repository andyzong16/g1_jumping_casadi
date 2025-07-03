from typing import Dict, Any
import numpy as np
import yaml
import matplotlib.pyplot as plt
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
    
    def export_trajectory(self, sol, hybrid_system, robot, filename="trajectory.yaml"):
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
                u_traj = domain_data['u']  # Input trajectories
                S = domain_data['S']

                # Go through the index key
                index_key = hybrid_system.domains[domain_name].index_key
                vars : Dict[str, np.ndarray] = {}
                vars["q"] = x_traj[index_key["q"][0]:index_key["q"][1], :].T    # Position trajectories
                vars["v"] = x_traj[index_key["v"][0]:index_key["v"][1], :].T    # Velocity trajectories
                vars["u"] = u_traj[index_key["u"][0]:index_key["u"][1], :].T    # Torque trajectory

                for key, value in index_key.items():
                    if key != "q" and key != "v" and key != "u":
                        print(f"{key}: {value}")
                        S_val = S if isinstance(S, float) else S[value[0]:value[1]]
                        vars[key] = u_traj[value[0]:value[1], :].T if key in hybrid_system.domains[domain_name].contact_frames else S_val

                # Convert for YAML: represent 2D arrays as dicts with row indices
                def format_for_yaml(val):
                    if isinstance(val, np.ndarray):
                        if val.ndim == 2:
                            return {i: row.tolist() for i, row in enumerate(val)}
                        else:
                            return val.tolist()
                    return val

                vars_serializable = {k: format_for_yaml(v) for k, v in vars.items()}

                class InlineListDumper(yaml.SafeDumper):
                    pass

                def represent_inline_list(dumper, data):
                    return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)

                InlineListDumper.add_representer(list, represent_inline_list)

                # Dump to YAML
                yaml.dump(vars_serializable, f, Dumper=InlineListDumper, default_flow_style=False)

                # Dump metadata
                metadata : Dict[str, Any] = {}
                
                # Look for virtual constraints to get spline order
                constraint_names = ["all_joints_virtual_constraint", "mixed_virtual_constraint"]
                for constraint_name in constraint_names:
                    constraint = hybrid_system.domains[domain_name].get_constraint_by_name(constraint_name)
                    if constraint:
                        metadata["spline_order"] = constraint.bezier_degree
                        break
                
                # If no virtual constraint found, use default
                if "spline_order" not in metadata:
                    metadata["spline_order"] = 5  # Default Bezier degree

                joint_names = list(robot.model.names)[2:]

                # Custom Dumper to force just 'joint_order' to be inline
                class FlowStyleList(list):
                    pass

                def represent_flow_style_list(dumper, data):
                    return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)

                yaml.add_representer(FlowStyleList, represent_flow_style_list)
                metadata["joint_order"] = FlowStyleList(joint_names)

                yaml.dump(metadata, f, default_flow_style=False)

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