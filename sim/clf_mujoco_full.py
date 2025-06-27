"""
Full CLF MuJoCo Simulation with G1 Solution Trajectories

This simulation uses the full CLF controller from src.controller.clf with 
Pinocchio integration and reference trajectories loaded from g1_solution.yaml.
"""

import os
import time
import math
import yaml
import numpy as np
import mujoco
import mujoco.viewer
from datetime import datetime
import csv
from sim.mujoco_robot import mujoco_robot

try:
    import pinocchio as pin
    from src.controller.clf import CLFQPController, CLFQPParams
    PINOCCHIO_AVAILABLE = True
except ImportError:
    print("Warning: Pinocchio not available. Using simplified PD controller.")
    PINOCCHIO_AVAILABLE = False


class BezierTrajectoryGenerator:
    """Handles Bezier curve evaluation for reference trajectories."""
    
    def __init__(self, yaml_path: str):
        """Load trajectory data from YAML file."""
        self.yaml_path = yaml_path  # Store path for later use
        with open(yaml_path, 'r') as file:
            data = yaml.safe_load(file)
        
        # Extract data
        self.bezier_coeffs = np.array(data['bezier_coeffs'])
        self.joint_order = data['joint_order']
        self.spline_order = data['spline_order']
        self.T = data['T'][0] if isinstance(data['T'], list) else data['T']
        
        # Reshape coefficients: [num_joints, num_control_points]
        num_control_points = self.spline_order + 1
        num_joints = len(self.joint_order)
        self.bezier_coeffs_reshaped = self.bezier_coeffs.reshape(
            num_joints, num_control_points)
        
        print(f"Loaded trajectory with {num_joints} joints, "
              f"{num_control_points} control points")
        print(f"Step period: {self.T} seconds")
    
    def evaluate_bezier(self, tau: float, order: int = 0) -> np.ndarray:
        """
        Evaluate Bezier curve at phase variable tau.
        
        Args:
            tau: Phase variable in [0, 1]
            order: 0 for position, 1 for velocity
            
        Returns:
            Joint positions/velocities as numpy array
        """
        tau = np.clip(tau, 0.0, 1.0)
        n_joints, n_control_points = self.bezier_coeffs_reshaped.shape
        degree = n_control_points - 1
        
        if order == 0:
            # Position evaluation
            result = np.zeros(n_joints)
            for i in range(n_control_points):
                binomial_coeff = math.comb(degree, i)
                bernstein = (binomial_coeff * (tau ** i) * 
                            ((1 - tau) ** (degree - i)))
                result += bernstein * self.bezier_coeffs_reshaped[:, i]
            return result
        
        elif order == 1:
            # Velocity evaluation
            result = np.zeros(n_joints)
            for i in range(degree):
                binomial_coeff = math.comb(degree - 1, i)
                bernstein = (binomial_coeff * (tau ** i) * 
                            ((1 - tau) ** (degree - 1 - i)))
                diff = (self.bezier_coeffs_reshaped[:, i + 1] - 
                       self.bezier_coeffs_reshaped[:, i])
                result += degree * bernstein * diff
            return result / self.T
        
        else:
            raise ValueError("order must be 0 or 1")


class CLFVirtualConstraint:
    """Virtual constraint function for CLF controller."""
    
    def __init__(self, trajectory_generator: BezierTrajectoryGenerator, joint_indices: list):
        self.traj_gen = trajectory_generator
        self.joint_indices = joint_indices
    
    def __call__(self, q_joints, tau):
        """Compute virtual constraint output y = q - q_desired(tau)."""
        q_desired = self.traj_gen.evaluate_bezier(tau, order=0)
        # Use the joint indices to extract the correct joints from q
        return q_joints - q_desired
    
    def jacobian(self,q):
        # maybe I should passing only actuated joint and return eye? concate zero 
        #for floating base at the beginning
        
        return np.concatenate([np.zeros((len(self.joint_indices),6)), np.eye(len(self.joint_indices))],axis=1)

class CLFPhaseVariable:
    """Phase variable function for CLF controller."""
    
    def __init__(self, step_period: float):
        self.step_period = step_period
        self.current_time = 0.0  # Will be updated during simulation
    
    def set_time(self, t):
        """Update the current time for phase computation."""
        self.current_time = t
    
    def __call__(self, q):
        """Compute phase variable tau from current time."""
        return (self.current_time % self.step_period) / self.step_period


class FullCLFMujocoSimulation:
    """Full MuJoCo simulation using CLF controller with G1 trajectories."""
    
    def __init__(self, robot_name: str = "g1_21j", scene_name: str = "basic_scene", 
                 yaml_path: str = "flat_walking.yaml",
                 urdf_path: str = "rsc/g1/g1_21j.urdf",
                 log: bool = True, log_dir: str = "logs"):
        """Initialize the full CLF MuJoCo simulation."""
        self.robot_name = robot_name
        self.scene_name = scene_name
        self.log = log
        self.log_dir = log_dir
        self.log_file = None
        
        # Load robot
        self.robot = mujoco_robot(robot_name, scene_name)
        self.mj_model = self.robot.mj_model
        self.mj_data = self.robot.mj_data
        
        # Load trajectory data
        self.traj_gen = BezierTrajectoryGenerator(yaml_path)
        
        # Initialize trajectory switching
        self.current_phase = 0  # 0 for original, 1 for remapped
        self.phase_duration = self.traj_gen.T
        self.R = self.build_relabel_matrix()
        
        # Initialize robot to first time point of trajectory
        self._initialize_robot_to_trajectory()
        
        # Setup joint mapping (assuming joint order matches)
        # Joint indices start at 7 (after base position/orientation)
        self.joint_indices = list(range(7, 7 + self.mj_model.nu))  # All actuated joints
        
        # Create virtual constraint and phase variable functions
        self.virtual_constraint = CLFVirtualConstraint(self.traj_gen, self.joint_indices)
        self.phase_variable = CLFPhaseVariable(self.traj_gen.T)
        
        # Create CLF controller
        self._create_clf_controller(urdf_path)
        
        # Simulation parameters
        self.dt = self.mj_model.opt.timestep
        self.sim_steps_per_control = 1  # Control at simulation rate
        
        # Setup logging
        if self.log:
            self._setup_logging()
        
        # Initialize state
        self.current_time = 0.0
        self.step_count = 0
    
    @staticmethod
    def build_relabel_matrix() -> np.ndarray:
        """
        Build a relabel (mirror symmetry) matrix R for the G1 humanoid model.
        Applies left/right swaps and sign flips to roll/yaw joints.

        Returns
        -------
        R : (nq, nq) numpy.ndarray
            Orthogonal permutation matrix such that q_mirrored = R @ q
        """

        R = np.eye(21)
        # ----------------------------
        # LEG relabeling
        # ----------------------------
        # Joint ordering in legs (6 DOF each)
        # [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]
        left_leg = np.array([0, 1, 2, 3, 4, 5])
        right_leg = np.array([6, 7, 8, 9, 10, 11])

        tmp = R[left_leg, :].copy()
        R[left_leg, :] = R[right_leg, :]
        R[right_leg, :] = tmp

        # Sign flips: hip_roll, hip_yaw, ankle_roll
        # left and right roll/yaw
        flip_leg = np.array([1, 2, 5, 7, 8, 11])
        R[flip_leg, :] *= -1

        # flip waist yaw
        R[12, :] *= -1

        # ----------------------------
        # ARM relabeling
        # ----------------------------
        # Starts after 12 leg joints + waist_yaw (1)
        arm_offset = 12 + 1
        left_arm = arm_offset + np.array([0, 1, 2, 3])
        right_arm = arm_offset + np.array([4, 5, 6, 7])

        tmp = R[left_arm, :].copy()
        R[left_arm, :] = R[right_arm, :]
        R[right_arm, :] = tmp

        # Sign flips: shoulder_roll, shoulder_yaw
        flip_arm = arm_offset + np.array([1, 2, 5, 6])  # left/right roll/yaw
        R[flip_arm, :] *= -1

        return R

    def _initialize_robot_to_trajectory(self):
        """Initialize the robot to the first time point of the trajectory."""
        # Load the full trajectory data to get initial state
        with open(self.traj_gen.yaml_path, 'r') as file:
            data = yaml.safe_load(file)
        
        # Get the first time point (index 0) from the trajectory
        q_init = np.array(data['q'][0])
        v_init = np.array(data['v'][0])

        #need to reorder quaternion to match mujoco order
        # pinocchio xyzw; mujoco wxyz
        quat_new = [q_init[6], q_init[3], q_init[4], q_init[5]]
        #convert linear velocity to global for mujoco
        R = pin.Quaternion(q_init[3:7]).toRotationMatrix()
        v_init[0:3] = R.dot(v_init[0:3])

        #set initial state
        q_init[3:7] = quat_new

        

        # Set the complete initial state
        self.mj_data.qpos[:] = q_init
        self.mj_data.qvel[:] = v_init
        
        # Forward kinematics to update the model
        mujoco.mj_forward(self.mj_model, self.mj_data)
        
        print("Initialized robot to trajectory start point")
        print(f"Full state positions: {q_init}")
        print(f"Full state velocities: {v_init}")
    
    def _create_clf_controller(self, urdf_path: str):
        """Create the CLF controller with Pinocchio integration."""
        # Extract PD gains from XML file
        self._extract_pd_gains_from_xml()
        
        if not PINOCCHIO_AVAILABLE:
            print("Using simplified PD controller (Pinocchio not available)")
            self.use_full_clf = False
            return
        
        try:
            # Load URDF into Pinocchio
            if not os.path.exists(urdf_path):
                print(f"URDF file not found: {urdf_path}")
                print("Using simplified PD controller")
                self.use_full_clf = False
                return
            
            print(f"Loading Pinocchio model from: {urdf_path}")
            # Define mesh directory for Pinocchio
            repo_root = os.environ.get("AMBER_TRAJ_OPT")    
            mesh_dir = os.path.join(repo_root, "rsc/g1")
            self.pin_model, self.collision_model, self.visual_model = (
                pin.buildModelsFromUrdf(urdf_path, mesh_dir,
                                       pin.JointModelFreeFlyer())
            )
            self.pin_data = pin.Data(self.pin_model)
            
            # Create CLF parameters using XML gains
            clf_params = CLFQPParams(
                kp=self.kp,  # Use XML gains
                kd=self.kd,  # Use XML gains
                alpha=10.0,
                u_min=[-100.0] * self.mj_model.nu,
                u_max=[100.0] * self.mj_model.nu
            )
            
            # Create CLF controller
            self.clf_controller = CLFQPController(
                self.pin_model,
                virtual_constraint_fun=self.virtual_constraint,
                phase_variable_fun=self.phase_variable,
                params=clf_params
            )
            
            self.use_full_clf = True
            print("Full CLF controller created successfully")
            
        except Exception as e:
            print(f"Error creating CLF controller: {e}")
            print("Falling back to simplified PD controller")
            self.use_full_clf = False
    
    def _setup_logging(self):
        """Setup logging directory and files."""
        now = datetime.now()
        timestamp_str = now.strftime("%Y-%m-%d-%H-%M-%S")
        new_folder_path = os.path.join(self.log_dir, f"full_clf_sim_{timestamp_str}")
        try:
            os.makedirs(new_folder_path, exist_ok=True)
            print(f"Created log directory: {new_folder_path}")
        except OSError as e:
            print(f"Error creating log directory {new_folder_path}: {e}")
        
        self.log_file = os.path.join(new_folder_path, "full_clf_sim_log.csv")
        
        # Write header
        header = ["time", "step_count", "phase_var", "controller_type"]
        header.extend([f"q_{i}" for i in range(self.mj_model.nq)])
        header.extend([f"dq_{i}" for i in range(self.mj_model.nv)])
        header.extend([f"q_des_{i}" for i in range(self.mj_model.nu)])
        header.extend([f"dq_des_{i}" for i in range(self.mj_model.nu)])
        header.extend([f"torque_{i}" for i in range(self.mj_model.nu)])
        
        with open(self.log_file, 'w', newline='') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(header)
    
    def compute_control(self, q, dq, tau):
        """Compute control torques using CLF controller."""
        # Get desired positions and velocities
        q_des = self.traj_gen.evaluate_bezier(tau, order=0)
        dq_des = self.traj_gen.evaluate_bezier(tau, order=1)
        
        if self.use_full_clf:
            try:
                # Use full CLF controller
                # Extract joint positions and velocities (skip base)
                # q_joints = q[7:]  # Skip base position/orientation
                # dq_joints = dq[6:]  # Skip base velocity
                
                # Update phase variable function with current time
                self.phase_variable.set_time(self.current_time)
                
                # Compute CLF control
                torque = self.clf_controller.compute_control(q, dq)
                
                # Ensure torque is the right shape
                if len(torque) != self.mj_model.nu:
                    print(f"Warning: Torque shape mismatch. Expected {self.mj_model.nu}, got {len(torque)}")
                    torque = np.zeros(self.mj_model.nu)
                
                controller_type = "CLF"
                
            except Exception as e:
                print(f"CLF controller failed: {e}")
                print("Falling back to PD controller")
                # Fall back to PD controller
                q_error = q[7:] - q_des
                dq_error = dq[6:] - dq_des
                torque = -self.kp * q_error - self.kd * dq_error
                controller_type = "PD_FALLBACK"
        else:
            # Use simple PD controller
            q_error = q[7:] - q_des  # Skip base position/orientation
            dq_error = dq[6:] - dq_des  # Skip base velocity
            
            # Apply gains
            torque = -self.kp * q_error - self.kd * dq_error
            controller_type = "PD"
        
        # Apply torque limits
        torque = np.clip(torque, -100.0, 100.0)
        
        return torque, q_des, dq_des, controller_type
    
    def log_data(self, tau, q_des, dq_des, torque, controller_type):
        """Log simulation data."""
        if not self.log:
            return
        
        log_data = [
            self.current_time,
            self.step_count,
            tau,
            controller_type
        ]
        log_data.extend(self.mj_data.qpos.tolist())
        log_data.extend(self.mj_data.qvel.tolist())
        log_data.extend(q_des.tolist())
        log_data.extend(dq_des.tolist())
        log_data.extend(torque.tolist())
        
        with open(self.log_file, 'a', newline='') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(log_data)
    
    def run(self, max_steps: int = 10000, real_time: bool = True):
        """Run the full CLF MuJoCo simulation."""
        print("Starting Full CLF MuJoCo simulation")
        print(f"Robot: {self.robot_name}, Scene: {self.scene_name}")
        print(f"Step period: {self.traj_gen.T} seconds")
        print(f"Simulation dt: {self.dt} seconds")
        print(f"Max steps: {max_steps}")
        print(f"Using full CLF: {self.use_full_clf}")
        
        with mujoco.viewer.launch_passive(self.mj_model, self.mj_data) as viewer:
            start_time = time.time()
            
            while viewer.is_running() and self.step_count < max_steps:
                # Check if it's time to switch trajectory phases
                self.check_and_switch_trajectory()
                
                # Update phase variable
                tau = (self.current_time % self.traj_gen.T) / self.traj_gen.T
                
                # Get current state
                q = self.mj_data.qpos
                dq = self.mj_data.qvel
                
                # Compute control
                torque, q_des, dq_des, controller_type = self.compute_control(q, dq, tau)
                
                # Apply control
                self.mj_data.ctrl[:] = torque
                
                # Step simulation
                mujoco.mj_step(self.mj_model, self.mj_data)
                
                # Update time and counters
                self.current_time += self.dt
                self.step_count += 1
                
                # Log data
                self.log_data(tau, q_des, dq_des, torque, controller_type)
                
                # Sync viewer
                viewer.sync()
                
                # if abs((self.current_time % 0.1)) < 1e-4:
                #     import pdb; pdb.set_trace()

                # Real-time pacing
                if real_time:
                    elapsed = time.time() - start_time
                    expected = self.current_time
                    if elapsed < expected:
                        time.sleep(expected - elapsed)
                
                # Print progress
                if self.step_count % 1000 == 0:
                    print(f"Step {self.step_count}, Time: {self.current_time:.2f}s, Phase: {tau:.3f}, Controller: {controller_type}")
        
        print(f"Simulation completed. Total steps: {self.step_count}")
        if self.log:
            print(f"Log saved to: {self.log_file}")
            # Plot trajectories after simulation
            self.plot_trajectories()
    
    def plot_trajectories(self):
        """Plot desired vs actual joint trajectories from logged data."""
        if not self.log or not self.log_file:
            print("No log data available for plotting")
            return
        
        try:
            import matplotlib.pyplot as plt
            import pandas as pd
            
            # Read logged data
            df = pd.read_csv(self.log_file)
            
            # Extract time and joint data
            time_data = df['time'].values
            num_joints = self.mj_model.nu
            
            # Create subplots for each joint
            fig, axes = plt.subplots(4, 5, figsize=(20, 16))
            axes = axes.flatten()
            
            for i in range(num_joints):
                if i < len(axes):
                    ax = axes[i]
                    
                    # Actual joint positions (skip base, start from joint 7)
                    actual_pos = df[f'q_{i+7}'].values
                    # Desired joint positions
                    desired_pos = df[f'q_des_{i}'].values
                    
                    # Plot trajectories
                    ax.plot(time_data, actual_pos, 'b-', label='Actual', linewidth=2)
                    ax.plot(time_data, desired_pos, 'r--', label='Desired', linewidth=2)
                    
                    # Calculate error
                    error = np.abs(actual_pos - desired_pos)
                    ax.plot(time_data, error, 'g:', label='Error', linewidth=1, alpha=0.7)
                    
                    ax.set_xlabel('Time (s)')
                    ax.set_ylabel('Position (rad)')
                    ax.set_title(f'Joint {i+1}')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    
                    # Add error statistics
                    rmse = np.sqrt(np.mean(error**2))
                    max_error = np.max(error)
                    ax.text(0.02, 0.98, f'RMSE: {rmse:.4f}\nMax: {max_error:.4f}', 
                           transform=ax.transAxes, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            # Hide unused subplots
            for i in range(num_joints, len(axes)):
                axes[i].set_visible(False)
            
            plt.tight_layout()
            
            # Save plot
            plot_path = self.log_file.replace('.csv', '_trajectories.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Trajectory plot saved to: {plot_path}")
            
            # Show plot
            plt.show()
            
            # Plot phase variable and controller info
            self.plot_phase_and_controller_info(df)
            
        except ImportError:
            print("Matplotlib not available. Install with: pip install matplotlib pandas")
        except Exception as e:
            print(f"Error plotting trajectories: {e}")
    
    def plot_phase_and_controller_info(self, df):
        """Plot phase variable and controller information."""
        try:
            import matplotlib.pyplot as plt
            
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8))
            
            time_data = df['time'].values
            phase_data = df['phase_var'].values
            
            # Plot phase variable
            ax1.plot(time_data, phase_data, 'b-', linewidth=2)
            ax1.set_xlabel('Time (s)')
            ax1.set_ylabel('Phase Variable τ')
            ax1.set_title('Trajectory Phase Variable Over Time')
            ax1.grid(True, alpha=0.3)
            ax1.set_ylim([0, 1])
            
            # Plot controller type
            controller_data = df['controller_type'].values
            # Convert controller types to numeric for plotting
            controller_map = {'PD': 0, 'CLF': 1, 'PD_FALLBACK': 2}
            controller_numeric = [controller_map.get(ctrl, 0) for ctrl in controller_data]
            
            ax2.plot(time_data, controller_numeric, 'r-', linewidth=2)
            ax2.set_xlabel('Time (s)')
            ax2.set_ylabel('Controller Type')
            ax2.set_title('Controller Type Over Time')
            ax2.set_yticks([0, 1, 2])
            ax2.set_yticklabels(['PD', 'CLF', 'PD_FALLBACK'])
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save plot
            plot_path = self.log_file.replace('.csv', '_phase_controller.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Phase/Controller plot saved to: {plot_path}")
            
            plt.show()
            
        except Exception as e:
            print(f"Error plotting phase/controller info: {e}")
    
    def switch_trajectory_phase(self):
        """Switch to the remapped trajectory by applying relabel matrix."""
        if self.current_phase == 0:
            # Switch to remapped trajectory (only once)
            self.current_phase = 1
            # Apply relabel matrix to Bezier coefficients
            traj_remapped = self.R @ self.traj_gen.bezier_coeffs_reshaped
            self.traj_gen.bezier_coeffs_reshaped = traj_remapped
            print(f"Switched to remapped trajectory at time {self.current_time:.3f}s")
    
    def check_and_switch_trajectory(self):
        """Check if it's time to switch trajectory phases."""
        # Switch once after the first step duration
        if self.current_time >= self.phase_duration and self.current_phase == 0:
            self.switch_trajectory_phase()
    
    def _extract_pd_gains_from_xml(self):
        """Extract PD gains from the XML file based on joint types."""
        # Define gains based on XML file classes
        gains = {
            'hip_pitch_pos': {'kp': 100, 'kd': 2},
            'hip_roll_pos': {'kp': 100, 'kd': 2},
            'hip_yaw_pos': {'kp': 100, 'kd': 2},
            'knee_pos': {'kp': 150, 'kd': 4},
            'ankle_pitch_pos': {'kp': 40, 'kd': 2},
            'ankle_roll_pos': {'kp': 40, 'kd': 2},
            'waist_yaw_pos': {'kp': 100, 'kd': 2},
            'shoulder_pitch_pos': {'kp': 100, 'kd': 2},
            'shoulder_roll_pos': {'kp': 100, 'kd': 2},
            'shoulder_yaw_pos': {'kp': 50, 'kd': 2},
            'elbow_pos': {'kp': 50, 'kd': 2},
            'wrist_roll_pos': {'kp': 50, 'kd': 2},
            'wrist_pitch_pos': {'kp': 50, 'kd': 2},
            'wrist_yaw_pos': {'kp': 50, 'kd': 2}
        }
        
        # Joint order in the robot (based on XML structure)
        joint_classes = [
            # Left leg
            'hip_pitch_pos', 'hip_roll_pos', 'hip_yaw_pos', 'knee_pos', 'ankle_pitch_pos', 'ankle_roll_pos',
            # Right leg  
            'hip_pitch_pos', 'hip_roll_pos', 'hip_yaw_pos', 'knee_pos', 'ankle_pitch_pos', 'ankle_roll_pos',
            # Waist
            'waist_yaw_pos',
            # Left arm
            'shoulder_pitch_pos', 'shoulder_roll_pos', 'shoulder_yaw_pos', 'elbow_pos',
            # Right arm
            'shoulder_pitch_pos', 'shoulder_roll_pos', 'shoulder_yaw_pos', 'elbow_pos'
        ]
        
        # Create gain arrays
        self.kp = np.array([gains[joint_class]['kp'] for joint_class in joint_classes])
        self.kd = np.array([gains[joint_class]['kd'] for joint_class in joint_classes])
        
        print(f"Loaded PD gains from XML:")
        print(f"Kp: {self.kp}")
        print(f"Kd: {self.kd}")
        
        return self.kp, self.kd


def main():
    """Main function to run the full CLF simulation."""
    # Create and run simulation
    sim = FullCLFMujocoSimulation(
        robot_name="g1_21j",
        scene_name="basic_scene",
        yaml_path="sim/flat_walking.yaml",
        urdf_path="rsc/g1/g1_21j.urdf",
        log=True,
        log_dir="logs"
    )
    
    # Run for 10 seconds
    max_steps = int(1.0 / sim.dt)
    sim.run(max_steps=max_steps, real_time=True)


if __name__ == "__main__":
    main() 