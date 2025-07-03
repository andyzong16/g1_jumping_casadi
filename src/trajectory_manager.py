from typing import Dict, Any
import numpy as np
import math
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
        
        
    
    def plot_from_yaml(self, filename, save_path):
        """Plot trajectory data directly from YAML file structure.
        
        Args:
            filename: Path to YAML file containing trajectory data
        """
        with open(filename, 'r') as f:
            data = yaml.safe_load(f)

        T = data['T']
        q_data = data['q']
        v_data = data['v']
        u_data = data['u']

        # TODO: Put back support for multiple domains
        # ---------- q ---------- #
        sorted_items = sorted(((int(k), q) for k, q in q_data.items()), key=lambda x: x[0])
        x_vals = np.linspace(0, T, len(sorted_items)) #[k for k, _ in sorted_items]
        q_matrix = [v for _, v in sorted_items]

        # Transpose to get each dimension over time
        q_array = np.array(q_matrix)  # shape: (num_timesteps, num_dims)
        num_dims = q_array.shape[1]

        # Determine subplot grid size (square-ish)
        cols = math.ceil(math.sqrt(num_dims))
        rows = math.ceil(num_dims / cols)

        # Create subplots
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
        axes = axes.flatten()

        for i in range(num_dims):
            ax = axes[i]
            ax.plot(x_vals, q_array[:, i])
            if i >= 7:
                ax.set_title(self.robot.model.names[i - 5])
                ax.set_ylabel("angle (rad)")
                ax.set_xlabel("time (s)")
            else:
                ax.set_title(f"base: {i}")
            ax.grid(True)

        axes[-1].set_xlabel("Timestep")

        plt.tight_layout()
        plt.savefig(save_path + "config_plots.png", dpi=400)
        plt.close()

        # ---------- v ---------- #
        sorted_items = sorted(((int(k), v) for k, v in v_data.items()), key=lambda x: x[0])
        v_matrix = [v for _, v in sorted_items]

        # Transpose to get each dimension over time
        v_array = np.array(v_matrix)  # shape: (num_timesteps, num_dims)
        num_dims = v_array.shape[1]

        # Determine subplot grid size (square-ish)
        cols = math.ceil(math.sqrt(num_dims))
        rows = math.ceil(num_dims / cols)

        # Create subplots
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
        axes = axes.flatten()

        for i in range(num_dims):
            ax = axes[i]
            ax.plot(x_vals, v_array[:, i])
            if i >= 7:
                ax.set_title(self.robot.model.names[i - 5])
                ax.set_ylabel("angular vel (rad/s)")
                ax.set_xlabel("time (s)")
            else:
                ax.set_title(f"base: {i}")
            ax.grid(True)

        axes[-1].set_xlabel("Timestep")

        plt.tight_layout()
        plt.savefig(save_path + "vel_plots.png", dpi=400)
        plt.close()

        # ---------- u ---------- #
        sorted_items = sorted(((int(k), u) for k, u in u_data.items()), key=lambda x: x[0])
        u_matrix = [u for _, u in sorted_items]

        # Transpose to get each dimension over time
        u_array = np.array(u_matrix)  # shape: (num_timesteps, num_dims)
        num_dims = u_array.shape[1]

        # Determine subplot grid size (square-ish)
        cols = math.ceil(math.sqrt(num_dims))
        rows = math.ceil(num_dims / cols)

        # Create subplots
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
        axes = axes.flatten()

        for i in range(num_dims):
            ax = axes[i]
            ax.plot(x_vals, u_array[:, i])
            if i >= 7:
                ax.set_title(self.robot.model.names[i - 5])
                ax.set_ylabel("torque (Nm)")
                ax.set_xlabel("time (s)")
            else:
                ax.set_title(f"base: {i}")
            ax.grid(True)

        axes[-1].set_xlabel("Timestep")

        plt.tight_layout()
        plt.savefig(save_path + "torque_plots.png", dpi=400)
        plt.close()
    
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