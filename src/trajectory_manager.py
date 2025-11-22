import sys
import logging
from typing import Dict, Any, List
import numpy as np
import math
import yaml
import matplotlib.pyplot as plt
from src.plotter import TrajectoryPlotter

logger = logging.getLogger(__name__)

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
        """Export trajectory data to a YAML file with domain-specific configurations nested under each domain."""
        domain_export_data = {}
        
        # Check for domain sequence and add to export data
        if not hasattr(hybrid_system, 'domain_sequence') or not hybrid_system.domain_sequence:
            raise ValueError("Hybrid system must have a domain_sequence attribute")
        
        domain_export_data["domain_sequence"] = hybrid_system.domain_sequence

        # Add trajectory name and type if available in config
        if self.config is not None:
            if 'name' in self.config:
                domain_export_data["name"] = self.config['name']
            if 'type' in self.config:
                domain_export_data["type"] = self.config['type']
            if 'conditioner' in self.config:
                domain_export_data["conditioner"] = self.config['conditioner']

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

            # Store bezier_coeffs separately for special handling
            bezier_coeffs_raw = None

            for key, value in index_key.items():
                if key != "q" and key != "v" and key != "u":
                    print(f"{key}: {value}")
                    S_val = [S] if isinstance(S, float) else S[value[0]:value[1]]
                    # S_val = S_val[0] if isinstance(S_val, np.ndarray) and len(S_val) == 1 else S_val
                    if key == "bezier_coeffs":
                        bezier_coeffs_raw = S_val
                    else:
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
            
            # Create domain-specific metadata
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

                        metadata["constraint_specs"] = formatted_specs

                        # Export frame info from virtual constraint with clearer naming
                        if hasattr(constraint, 'frame'):
                            metadata["ref_frame"] = constraint.frame
                        if hasattr(constraint, 'frame_domain'):
                            metadata["ref_frame_domain"] = constraint.frame_domain
                        if hasattr(constraint, 'ref_frame_type'):
                            metadata["reference_frame_type"] = constraint.ref_frame_type
                    break
            
            # If no virtual constraint found, use default
            if "spline_order" not in metadata:
                metadata["spline_order"] = 5  # Default Bezier degree
            
            # Add joint order for this domain
            joint_names = list(robot.model.names)[2:]
            metadata["joint_order"] = joint_names

            # Add contact frames and contact bodies for this domain
            metadata["contact_frames"] = hybrid_system.domains[domain_name].contact_frames
            if hybrid_system.domains[domain_name].contact_bodies:
                metadata["contact_bodies"] = hybrid_system.domains[domain_name].contact_bodies

            # Process bezier coefficients if they exist
            if bezier_coeffs_raw is not None:
                bezier_degree = metadata.get("spline_order", 5)
                coeffs_per_constraint = bezier_degree + 1

                # Get the constraint to understand the structure
                constraint = None
                for constraint_name in constraint_names:
                    constraint = hybrid_system.domains[domain_name].get_constraint_by_name(constraint_name)
                    if constraint:
                        break

                # Organize bezier coefficients by joints and frames
                bezier_coeffs_dict = {"joints": {}, "frames": {}}

                if constraint and hasattr(constraint, 'constraint_specs'):
                    # Mixed virtual constraint with specs
                    coeff_idx = 0
                    for spec in constraint.constraint_specs:
                        spec_type = spec.get("type", "")

                        if spec_type == "joint":
                            # Joint constraints
                            indices = spec.get("indices", [])
                            joint_names_for_spec = self._map_indices_to_joint_names([int(x) for x in indices])
                            for joint_name in joint_names_for_spec:
                                start_idx = coeff_idx * coeffs_per_constraint
                                end_idx = start_idx + coeffs_per_constraint
                                bezier_coeffs_dict["joints"][joint_name] = format_for_yaml(
                                    np.array(bezier_coeffs_raw[start_idx:end_idx])
                                )
                                coeff_idx += 1

                        elif spec_type in ["ee_pos", "ee_ori", "com_pos"]:
                            # End effector constraints
                            if spec_type == "com_pos":
                                frame = "com"
                            else:
                                frame = spec.get("frame", "unknown")
                            axes = spec.get("axes", [0, 1, 2])
                            axis_names = {0: "x", 1: "y", 2: "z"}

                            if frame not in bezier_coeffs_dict["frames"]:
                                bezier_coeffs_dict["frames"][frame] = {}

                            for axis in axes:
                                # Remove "ee_" and "com_" prefixes from the type name
                                type_suffix = spec_type.replace("ee_", "").replace("com_", "")
                                axis_name = f"{type_suffix}_{axis_names.get(axis, str(axis))}"
                                start_idx = coeff_idx * coeffs_per_constraint
                                end_idx = start_idx + coeffs_per_constraint
                                bezier_coeffs_dict["frames"][frame][axis_name] = format_for_yaml(
                                    np.array(bezier_coeffs_raw[start_idx:end_idx])
                                )
                                coeff_idx += 1
                else:
                    # Fallback: if no constraint_specs, just export as flat list
                    bezier_coeffs_dict = format_for_yaml(np.array(bezier_coeffs_raw))

                # Add to vars_serializable
                vars_serializable["bezier_coeffs"] = bezier_coeffs_dict

            # Combine trajectory data with metadata under the domain name
            domain_export_data[domain_name] = {**vars_serializable, **metadata}
        
        # Define BlockList class for special formatting
        class BlockList(list):
            pass
            
        # Convert constraint_specs to BlockList for special formatting
        for domain_name, domain_data in domain_export_data.items():
            if 'constraint_specs' in domain_data:
                domain_data['constraint_specs'] = BlockList(domain_data['constraint_specs'])
        
        # Export all domains to file with inline formatting
        with open(filename, "w") as f:
            
            # Custom dumper for inline formatting
            class InlineDumper(yaml.SafeDumper):
                def represent_regular_list(self, data):
                    # Regular lists - inline (flow style)
                    return self.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)
                
                def represent_block_list(self, data):
                    # Block lists (like constraint_specs) - block style
                    return self.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=False)
                
                def represent_dict(self, data):
                    # Keep dicts in block style
                    return self.represent_mapping('tag:yaml.org,2002:map', data, flow_style=False)
            
            # Add representers
            InlineDumper.add_representer(list, InlineDumper.represent_regular_list)
            InlineDumper.add_representer(BlockList, InlineDumper.represent_block_list)
            InlineDumper.add_representer(dict, InlineDumper.represent_dict)
            
            yaml.dump(domain_export_data, f, Dumper=InlineDumper, default_flow_style=False)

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
            # Skip if this is not trajectory data (should be a dict with 'q', 'v', 'u' keys)
            if not isinstance(domain_data, dict) or 'q' not in domain_data:
                continue
                
            # Get number of timesteps from any trajectory array
            n_steps = len(domain_data['q'])

            # Find the corresponding domain configuration
            domain_config = None
            for domain in self.config['domains']:
                if domain['name'] == domain_name:
                    domain_config = domain
                    break
            
            if domain_config is None:
                raise ValueError(f"Domain '{domain_name}' not found in configuration")
                
            force_dof = domain_config['force_dof']
            contact_frames = domain_config['contact_frames']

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
                    if abs(np.linalg.norm(domain_data['q'][key][3:7]) - 1.0) > 1e-4:
                        logger.warning("WARNING: Quaternion is NOT normalized!")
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
                    bezier_data = domain_data['bezier_coeffs']
                    # New structure: organize by joints and frames
                    # Reconstruct the flat list in the correct order based on constraint_specs
                    all_coeffs = []

                    if 'constraint_specs' in domain_data:
                        # Reconstruct based on constraint_specs order
                        for spec in domain_data['constraint_specs']:
                            spec_type = spec.get("type", "")

                            if spec_type == "joint":
                                # Get joint names from spec
                                joint_names_for_spec = spec.get("joint_names", [])
                                for joint_name in joint_names_for_spec:
                                    if joint_name in bezier_data.get("joints", {}):
                                        all_coeffs.extend(bezier_data["joints"][joint_name])

                            elif spec_type in ["ee_pos", "ee_ori", "com_pos"]:
                                # Get end effector coefficients
                                if spec_type == "com_pos":
                                    frame = "com"
                                else:
                                    frame = spec.get("frame", "unknown")
                                axes = spec.get("axes", [0, 1, 2])
                                axis_names = {0: "x", 1: "y", 2: "z"}

                                if frame in bezier_data.get("frames", {}):
                                    for axis in axes:
                                        # Remove "ee_" and "com_" prefixes from the type name
                                        type_suffix = spec_type.replace("ee_", "").replace("com_", "")
                                        axis_name = f"{type_suffix}_{axis_names.get(axis, str(axis))}"
                                        if axis_name in bezier_data["frames"][frame]:
                                            all_coeffs.extend(bezier_data["frames"][frame][axis_name])
                    else:
                        # No constraint_specs, just collect all coefficients
                        # First joints, then frames
                        for joint_coeffs in bezier_data.get("joints", {}).values():
                            all_coeffs.extend(joint_coeffs)
                        for ee_frame in bezier_data.get("frames", {}).values():
                            for ee_coeffs in ee_frame.values():
                                all_coeffs.extend(ee_coeffs)

                    S.extend(all_coeffs)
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
        
        
    
    def plot_from_yaml(self, filename: str, domain_sequence: List[str], save_path: str):
        """Plot trajectory data from all domains in the YAML file.
        
        Args:
            filename: Path to YAML file containing trajectory data
            save_path: Path to save the plots
        """
        print(f"Attempting to plot the trajectory from {filename}...")
        with open(filename, 'r') as f:
            all_data = yaml.safe_load(f)

        domains_data = {}

        # Collect data from all domains
        all_q_arrays = []
        all_v_arrays = []
        all_u_arrays = []
        all_grf_data = []
        all_x_vals = []
        domain_names = []
        total_time = 0

        # for domain_name, data in domains_data.items():
        for domain in domain_sequence:
            domains_data[domain] = all_data[domain]

            data = domains_data[domain]
            T = data.get('T')[0]
            q_data = data['q']
            v_data = data['v']
            u_data = data['u']

            # Sort and convert to arrays
            sorted_q = sorted(((int(k), q) for k, q in q_data.items()), key=lambda x: x[0])
            sorted_v = sorted(((int(k), v) for k, v in v_data.items()), key=lambda x: x[0])
            sorted_u = sorted(((int(k), u) for k, u in u_data.items()), key=lambda x: x[0])

            # Create time values for this domain
            x_vals = np.linspace(total_time, total_time + T, len(sorted_q))
            
            # Convert to arrays
            q_array = np.array([v for _, v in sorted_q])
            v_array = np.array([v for _, v in sorted_v])
            u_array = np.array([v for _, v in sorted_u])

            all_q_arrays.append(q_array)
            all_v_arrays.append(v_array)
            all_u_arrays.append(u_array)
            all_x_vals.append(x_vals)
            domain_names.append(domain)
            
            # Check for ground reaction force data
            grf_data_for_domain = {}
            metadata_keys = ['T', 'q', 'v', 'u', 'constraint_specs', 'joint_order', 'spline_order',
                           'bezier_coeffs', 'contact_frames', 'contact_bodies', 'ref_frame',
                           'ref_frame_domain', 'reference_frame_type']
            for key in data.keys():
                if key not in metadata_keys:
                    # This is likely a contact frame with force data
                    grf_raw_data = data[key]
                    sorted_grf = sorted(((int(k), grf) for k, grf in grf_raw_data.items()), key=lambda x: x[0])
                    grf_array = np.array([v for _, v in sorted_grf])
                    grf_data_for_domain[key] = grf_array
            
            all_grf_data.append(grf_data_for_domain)
            total_time += T

        # Determine dimensions from first domain
        num_dims = all_q_arrays[0].shape[1]
        cols = math.ceil(math.sqrt(num_dims))
        rows = math.ceil(num_dims / cols)

        # ---------- q ---------- #
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
        axes = axes.flatten()

        for i in range(num_dims):
            ax = axes[i]
            for domain_idx, (q_array, x_vals, domain_name) in enumerate(zip(all_q_arrays, all_x_vals, domain_names)):
                ax.plot(x_vals, q_array[:, i], label=domain_name, alpha=0.8)
            
            if i >= 7:
                ax.set_title(self.robot.model.names[i - 5])
                ax.set_ylabel("angle (rad)")
                ax.set_xlabel("time (s)")
            else:
                ax.set_title(f"base: {i}")
            ax.grid(True)
            if i == 0:  # Add legend to first subplot
                ax.legend()

        plt.tight_layout()
        plt.savefig(save_path + "config_plots.png", dpi=400)
        plt.close()

        # ---------- v ---------- #
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
        axes = axes.flatten()

        for i in range(num_dims - 1):
            ax = axes[i]
            for domain_idx, (v_array, x_vals, domain_name) in enumerate(zip(all_v_arrays, all_x_vals, domain_names)):
                ax.plot(x_vals, v_array[:, i], label=domain_name, alpha=0.8)
                
            if i >= 7:
                ax.set_title(self.robot.model.names[i - 5])
                ax.set_ylabel("angular vel (rad/s)")
                ax.set_xlabel("time (s)")
            else:
                ax.set_title(f"base: {i}")
            ax.grid(True)
            if i == 0:  # Add legend to first subplot
                ax.legend()

        plt.tight_layout()
        plt.savefig(save_path + "vel_plots.png", dpi=400)
        plt.close()

        # ---------- u ---------- #
        # Use dimensions from first domain for u as well
        u_num_dims = all_u_arrays[0].shape[1]
        cols = math.ceil(math.sqrt(u_num_dims))
        rows = math.ceil(u_num_dims / cols)
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
        axes = axes.flatten()

        for i in range(u_num_dims):
            ax = axes[i]
            for domain_idx, (u_array, x_vals, domain_name) in enumerate(zip(all_u_arrays, all_x_vals, domain_names)):
                ax.plot(x_vals, u_array[:, i], label=domain_name, alpha=0.8)
                
            if i < len(self.robot.model.names) - 2:
                ax.set_title(self.robot.model.names[i + 2])
                ax.set_ylabel("torque (Nm)")
                ax.set_xlabel("time (s)")
            else:
                ax.set_title(f"input: {i}")
            ax.grid(True)
            if i == 0:  # Add legend to first subplot
                ax.legend()

        plt.tight_layout()
        plt.savefig(save_path + "torque_plots.png", dpi=400)
        plt.close()

        # ---------- Ground Reaction Forces ---------- #
        # Check if any domain has ground reaction force data
        all_contact_frames = set()
        for grf_data in all_grf_data:
            all_contact_frames.update(grf_data.keys())
        
        if all_contact_frames:
            for contact_frame in all_contact_frames:
                # Create plots for both forces and moments (6 subplots total)
                fig, axes = plt.subplots(3, 2, figsize=(16, 9))
                force_labels = ['fx', 'fy', 'fz']
                moment_labels = ['mx', 'my', 'mz']
                
                # Plot forces in left column
                for i, force_label in enumerate(force_labels):
                    ax = axes[i, 0]
                    for domain_idx, (grf_data, x_vals, domain_name) in enumerate(zip(all_grf_data, all_x_vals, domain_names)):
                        if contact_frame in grf_data:
                            grf_array = grf_data[contact_frame]
                            ax.plot(x_vals, grf_array[:, i], label=domain_name, alpha=0.8)
                    
                    ax.set_title(f'{contact_frame} - {force_label}')
                    ax.set_ylabel('Force (N)')
                    ax.grid(True)
                    if i == 0:  # Add legend to first subplot
                        ax.legend()
                    if i == 2:  # Only bottom subplot gets x-label
                        ax.set_xlabel('Time (s)')
                
                # Plot moments in right column
                for i, moment_label in enumerate(moment_labels):
                    ax = axes[i, 1]
                    for domain_idx, (grf_data, x_vals, domain_name) in enumerate(zip(all_grf_data, all_x_vals, domain_names)):
                        if contact_frame in grf_data:
                            grf_array = grf_data[contact_frame]
                            ax.plot(x_vals, grf_array[:, i+3], label=domain_name, alpha=0.8)
                    
                    ax.set_title(f'{contact_frame} - {moment_label}')
                    ax.set_ylabel('Moment (Nm)')
                    ax.grid(True)
                    if i == 0:  # Add legend to first subplot
                        ax.legend()
                    if i == 2:  # Only bottom subplot gets x-label
                        ax.set_xlabel('Time (s)')
                
                plt.tight_layout()
                plt.savefig(save_path + f"grf_{contact_frame}.png", dpi=400)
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