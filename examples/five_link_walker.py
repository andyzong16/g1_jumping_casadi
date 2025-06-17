#!/usr/bin/env python3
"""
5-Link Walker Trajectory Optimization Example

This example demonstrates the complete trajectory optimization process
for a simple 5-link walker robot, including:
- Robot model setup with Pinocchio
- Hybrid dynamics with contact constraints
- Trajectory optimization
- Meshcat visualization
- Results analysis and plotting
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import os
from typing import Dict, Any
import pinocchio as pin

from src.robot import Robot
from src.dynamics import HybridDynamics
from src.optimizer import TrajectoryOptimizer
from src.utils import Logger, RobotVisualizer, TrajectoryLogger


class FiveLinkWalker:
    """5-Link Walker robot for trajectory optimization."""
    
    def __init__(self, timestep: float = 0.05):
        self.logger = Logger("FiveLinkWalker")
        self.timestep = timestep
        
        # Use the Rabbit URDF
        self.urdf_path = "rabbit.urdf"
        
        # Check if URDF exists
        if not os.path.exists(self.urdf_path):
            self.logger.error(f"URDF file {self.urdf_path} not found!")
            raise FileNotFoundError(f"URDF file {self.urdf_path} not found!")
        
        self.logger.info(f"Using URDF: {self.urdf_path}")
        
        # Initialize robot with planar floating base
        self.robot = Robot(urdf_path=self.urdf_path, timestep=timestep, 
                          add_planar_floating_base=True)
        self.dynamics = HybridDynamics(self.robot)
        
        # Optimization parameters
        self.N = 100  # Number of time steps
        self.dt = timestep
        self.optimizer = TrajectoryOptimizer(self.dynamics, N=self.N, 
                                           dt=self.dt)
        
        # Trajectory logger
        self.traj_logger = TrajectoryLogger("walker_optimization.log")
        
        self.logger.info("5-link walker initialized successfully")
    
    def setup_optimization_problem(self) -> Dict[str, Any]:
        """Setup the optimization problem for walking."""
        self.logger.info("Setting up optimization problem...")
        
        # Print robot info for debugging
        self.logger.info(f"Robot DOF: nq={self.robot.nq}, nv={self.robot.nv}")
        self.logger.info(f"Joint names: {list(self.robot.model.names)}")
        
        # Initial state (standing pose) - 8 DOF: [x, y, cos(yaw), sin(yaw), LeftHip, LeftKnee, RightHip, RightKnee]
        x0 = np.zeros(self.robot.nq + self.robot.nv)
        x0[0] = 0.0  # x position
        x0[1] = 0.0  # y position  
        x0[2] = 1.0  # cos(yaw) = 1 for yaw = 0
        x0[3] = 0.0  # sin(yaw) = 0 for yaw = 0
        x0[4] = 0.1  # LeftHip
        x0[5] = 0.2  # LeftKnee
        x0[6] = -0.1  # RightHip
        x0[7] = 0.2  # RightKnee
        
        # Add small non-zero velocities to avoid numerical issues
        x0[8] = 0.01   # x velocity
        x0[9] = 0.0    # y velocity
        x0[10] = 0.0   # yaw velocity
        x0[11] = 0.01  # LeftHip velocity
        x0[12] = 0.01  # LeftKnee velocity
        x0[13] = 0.01  # RightHip velocity
        x0[14] = 0.01  # RightKnee velocity
        
        # Final state (one step forward)
        xf = np.zeros(self.robot.nq + self.robot.nv)
        xf[0] = 0.5  # x position (one step forward)
        xf[1] = 0.0  # y position
        xf[2] = 1.0  # cos(yaw) = 1 for yaw = 0
        xf[3] = 0.0  # sin(yaw) = 0 for yaw = 0
        xf[4] = -0.1  # LeftHip
        xf[5] = 0.2  # LeftKnee
        xf[6] = 0.1   # RightHip
        xf[7] = 0.2   # RightKnee
        
        # Add small non-zero velocities to avoid numerical issues
        xf[8] = 0.01   # x velocity
        xf[9] = 0.0    # y velocity
        xf[10] = 0.0   # yaw velocity
        xf[11] = 0.01  # LeftHip velocity
        xf[12] = 0.01  # LeftKnee velocity
        xf[13] = 0.01  # RightHip velocity
        xf[14] = 0.01  # RightKnee velocity
        
        # Walking parameters
        swing_params = {
            'num_swings': 2,  # Two steps
            'nodes': [50, 50],  # 50 nodes per step
            'time_into_swing': 0.0,
            'apex': 0.1,  # Maximum height during swing
            'final_height': 0.0
        }
        
        return {
            'x0': x0,
            'xf': xf,
            'swing_params': swing_params
        }
    
    def solve_optimization(self) -> Dict[str, Any]:
        """Solve the trajectory optimization problem."""
        self.logger.info("Starting trajectory optimization...")
        
        # Setup problem
        problem_data = self.setup_optimization_problem()
        
        # Solve
        start_time = time.time()
        solution = self.optimizer.solve(
            problem_data['x0'],
            problem_data['xf'],
            problem_data['swing_params']
        )
        end_time = time.time()
        
        # Log results
        self.traj_logger.log_solution(
            success=solution['success'],
            final_cost=solution.get('cost', 0.0),
            total_time=end_time - start_time,
            num_iterations=100
        )
        
        return solution
    
    def visualize_solution(self, solution: Dict[str, Any]):
        """Visualize the optimized trajectory."""
        if not solution['success']:
            self.logger.error("Cannot visualize failed solution")
            return
        self.logger.info("Opening 3D visualization...")
        # Load visual model from URDF
        visual_model = None
        try:
            if hasattr(pin, 'buildVisualModelFromUrdf'):
                visual_model = pin.buildVisualModelFromUrdf(self.robot.model, self.urdf_path)
            else:
                visual_model = pin.buildGeomFromUrdf(self.robot.model, self.urdf_path, pin.GeometryType.VISUAL)
        except Exception as e:
            self.logger.warning(f"Could not load visual model: {e}")
        # Create visualizer
        visualizer = RobotVisualizer(
            robot_model=self.robot.model,
            visual_model=visual_model
        )
        # Extract trajectory
        q_traj = solution['x'][:self.robot.nq, :]
        # Add visualization elements
        visualizer.add_coordinate_frame("world_origin", np.zeros(3))
        visualizer.add_point("start", np.array([0.0, 0, 0.8]), 
                           color=(0, 1, 0), size=0.1)
        visualizer.add_point("target", np.array([0.5, 0, 0.8]), 
                           color=(1, 0, 0), size=0.1)
        # Visualize trajectory
        self.logger.info("Playing trajectory animation...")
        visualizer.visualize_trajectory(q_traj, dt=0.1, loop=True)
        # Keep visualization open
        input("Press Enter to close visualization...")
        visualizer.close()
    
    def plot_results(self, solution: Dict[str, Any]):
        """Plot optimization results."""
        if not solution['success']:
            self.logger.error("Cannot plot failed solution")
            return
        
        self.logger.info("Creating plots...")
        
        # Time vector
        t = np.linspace(0, self.dt * self.N, self.N + 1)
        t_u = np.linspace(0, self.dt * self.N, self.N)
        
        # Create figure
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        fig.suptitle('5-Link Walker Trajectory Optimization Results', 
                    fontsize=16)
        
        # Plot positions
        joint_names = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 
                      'left_hip', 'left_knee', 'right_hip', 'right_knee']
        
        for i in range(min(6, self.robot.nq)):
            axes[0, 0].plot(t, solution['x'][i, :], 
                           label=joint_names[i], linewidth=2)
        axes[0, 0].set_xlabel('Time [s]')
        axes[0, 0].set_ylabel('Position')
        axes[0, 0].set_title('Base Positions')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        for i in range(6, self.robot.nq):
            axes[0, 1].plot(t, solution['x'][i, :], 
                           label=joint_names[i], linewidth=2)
        axes[0, 1].set_xlabel('Time [s]')
        axes[0, 1].set_ylabel('Position [rad]')
        axes[0, 1].set_title('Joint Positions')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot velocities
        for i in range(min(6, self.robot.nv)):
            axes[1, 0].plot(t, solution['x'][self.robot.nq + i, :], 
                           label=f'v_{joint_names[i]}', linewidth=2)
        axes[1, 0].set_xlabel('Time [s]')
        axes[1, 0].set_ylabel('Velocity')
        axes[1, 0].set_title('Base Velocities')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        for i in range(6, self.robot.nv):
            axes[1, 1].plot(t, solution['x'][self.robot.nq + i, :], 
                           label=f'v_{joint_names[i]}', linewidth=2)
        axes[1, 1].set_xlabel('Time [s]')
        axes[1, 1].set_ylabel('Velocity [rad/s]')
        axes[1, 1].set_title('Joint Velocities')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        # Plot control inputs
        for i in range(self.robot.nj_act):
            axes[2, 0].plot(t_u, solution['u'][i, :], 
                           label=f'u_{i+1}', linewidth=2)
        axes[2, 0].set_xlabel('Time [s]')
        axes[2, 0].set_ylabel('Control Input [Nm]')
        axes[2, 0].set_title('Control Inputs')
        axes[2, 0].legend()
        axes[2, 0].grid(True)
        
        # Plot cost evolution
        if 'cost_history' in solution:
            axes[2, 1].plot(solution['cost_history'], linewidth=2)
            axes[2, 1].set_xlabel('Iteration')
            axes[2, 1].set_ylabel('Cost')
            axes[2, 1].set_title('Cost Evolution')
            axes[2, 1].set_yscale('log')
            axes[2, 1].grid(True)
        
        plt.tight_layout()
        plt.show()
        
        # Save plots
        plt.savefig('walker_optimization_results.png', dpi=300, 
                   bbox_inches='tight')
        self.logger.info("Plots saved to walker_optimization_results.png")
    
    def run_complete_example(self):
        """Run the complete walker example."""
        self.logger.info("=== 5-Link Walker Trajectory Optimization ===")
        
        try:
            # Solve optimization
            solution = self.solve_optimization()
            
            if solution['success']:
                self.logger.info("Optimization successful!")
                
                # Plot results
                self.plot_results(solution)
                
                # Visualize trajectory
                self.visualize_solution(solution)
                
                # Save data
                self.traj_logger.save_data("walker_optimization_data.json")
                self.logger.info("Optimization data saved")
                
            else:
                self.logger.error("Optimization failed!")
                
        except Exception as e:
            self.logger.error(f"Error in optimization: {e}")
            raise
        
        finally:
            # Cleanup
            if os.path.exists(self.urdf_path):
                os.remove(self.urdf_path)


def main():
    """Main function to run the walker example."""
    # Create and run walker
    walker = FiveLinkWalker(timestep=0.05)
    walker.run_complete_example()


if __name__ == "__main__":
    main() 