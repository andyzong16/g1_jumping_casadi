from typing import Dict, Any, List
import numpy as np
import math
import yaml
import matplotlib.pyplot as plt
from src.plotter import TrajectoryPlotter


class TrajectoryManager:
    """Class to handle trajectory data export and visualization."""
    
    def __init__(self, robot, config = None):
        """Initialize the trajectory manager.
        
        Args:
            robot: Robot instance containing model information
        """
        self.robot = robot
        self.plotter = TrajectoryPlotter(robot)
        self.config = config

    def _map_indices_to_joint_names(self, indices: List[int]) -> List[str]:
        """Map joint indices back to joint names.
        
        Args:
            indices: List of joint indices
            
        Returns:
            List of joint names corresponding to the indices
        """
        joint_names = []
        # Get all joint names from robot model (skip world and root joints)
        all_joint_names = list(self.robot.model.names)[2:]  # Skip world and root
        
        for idx in indices:
            if 0 <= idx < len(all_joint_names):
                joint_names.append(all_joint_names[idx])
            else:
                print(f"Warning: Joint index {idx} out of range, using index as name")
                joint_names.append(f"joint_{idx}")
        
        return joint_names

    def export_trajectory(self, sol, hybrid_system, robot, filename="trajectory.yaml"):
        """Export trajectory data to a YAML file with a top-level domain name key."""
        with open(filename, "w") as f:
            for domain_name, domain_data in sol.items():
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
                # Dump to YAML with domain name as top-level key
                yaml.dump({domain_name: vars_serializable}, f, Dumper=InlineListDumper, default_flow_style=False)
                # Dump metadata
                metadata : Dict[str, Any] = {}
                # Look for virtual constraints to get spline order
                constraint_names = ["all_joints_virtual_constraint", "mixed_virtual_constraint"]
                for constraint_name in constraint_names:
                    constraint = hybrid_system.domains[domain_name].get_constraint_by_name(constraint_name)
                    if constraint:
                        metadata["spline_order"] = constraint.bezier_degree
                        if constraint_name == "mixed_virtual_constraint":
                            # Format constraint_specs for YAML export with inline formatting
                            formatted_specs = []
                            for spec in constraint.constraint_specs:
                                formatted_spec = {}
                                for key, value in spec.items():
                                    if key == "indices" and isinstance(value, (list, np.ndarray)):
                                        # Map indices back to joint names
                                        joint_names = self._map_indices_to_joint_names([int(x) for x in value])
                                        formatted_spec["joint_names"] = joint_names
                                    elif key == "axes" and isinstance(value, (list, np.ndarray)):
                                        formatted_spec[key] = [int(x) for x in value]
                                    else:
                                        formatted_spec[key] = value
                                formatted_specs.append(formatted_spec)
                            
                            # Create custom classes for inline formatting of axes/indices
                            class InlineList(list):
                                pass
                            
                            def represent_inline_list(dumper, data):
                                return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)
                            
                            yaml.add_representer(InlineList, represent_inline_list)
                            
                            # Format the constraint specs with inline axes/indices
                            formatted_specs_with_inline = []
                            for spec in formatted_specs:
                                formatted_spec = {}
                                for key, value in spec.items():
                                    if key in ["axes", "joint_names"] and isinstance(value, list):
                                        formatted_spec[key] = InlineList(value)
                                    else:
                                        formatted_spec[key] = value
                                formatted_specs_with_inline.append(formatted_spec)
                            
                            metadata["constraint_specs"] = formatted_specs_with_inline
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
                
                # Use the custom dumper for metadata
                yaml.dump(metadata, f, default_flow_style=False)

    def load_trajectory(self, filename):
        """Load trajectory data from a YAML file.
        
        Args:
            filename: Input YAML filename
            
        Returns:
            Dictionary containing loaded trajectory data in the same format as optimizer output
        """
        if self.config is None:
            raise ValueError('The trajectory manager must be given a config to load from a file.')

        with open(filename, 'r') as f:
            yaml_data = yaml.safe_load(f)
        
        # Convert the YAML data back to the optimizer's solution format
        sol = {}
        for domain_name, domain_data in yaml_data.items():
            # Get number of timesteps from any trajectory array
            if domain_name in ["joint_order","spline_order","constraint_specs"]:
                continue
            n_steps = len(domain_data['q'])

            force_dof = self.config['domain']['force_dof']
            contact_frames = self.config['domain']['contact_frames']

            # Initialize state and input arrays
            if self.robot.planar:
                print("warning: planar robot not supported")
            else:
                nq = self.robot.model.nq
                nv = self.robot.model.nv
                x = np.zeros((nq + nv, n_steps))
                u = np.zeros((self.robot.nj_act + force_dof*len(contact_frames), n_steps))
                # Fill in x and u from the YAML data
                for i in range(n_steps):
                    # Support both int and str keys
                    key = str(i) if str(i) in domain_data['q'] else i
                    x[:nq, i] = np.array(domain_data['q'][key], dtype=float)
                    x[nq:, i] = np.array(domain_data['v'][key], dtype=float)
                    u[:self.robot.nj_act, i] = np.array(domain_data['u'][key], dtype=float)

                    u_idx = self.robot.nj_act
                    for contact in contact_frames:
                        # TODO: Get this in the correct order
                        u[u_idx:u_idx + force_dof, i] = np.array(domain_data[contact][key])
                        u_idx += force_dof

                # Set S (time/auxiliary variable)
                S = []  # Default value'
                #need to check whether there's virtrual constraint, if yes, also load those 
                #i.e. s[0] is T and then s[1:num_coeff] is bezier_coeffs
                if 'time' in domain_data:
                    S = domain_data['time']
                elif 'T' in domain_data:
                    # T may be a list or a float
                    T_val = domain_data['T']
                    if isinstance(T_val, list):
                        S = T_val
                    else:
                        S.append(T_val)
                if 'bezier_coeffs' in domain_data:
                    S.extend(domain_data['bezier_coeffs'])
                S = np.array(S)
                sol[domain_name] = {
                    'x': x,
                    'u': u,
                    'S': S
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
            data = data[self.config['domain']['name']] # TODO: Make this not hard-coded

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