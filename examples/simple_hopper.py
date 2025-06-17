import numpy as np
import matplotlib.pyplot as plt
from src.robot import Robot
from src.dynamics import HybridDynamics
from src.optimizer import TrajectoryOptimizer
from src.utils import Logger, RobotVisualizer, TrajectoryLogger


def main():
    # Initialize logger
    logger = Logger("SimpleHopper")
    logger.info("Starting trajectory optimization example")
    
    # Create trajectory logger
    traj_logger = TrajectoryLogger("optimization_log.txt")
    
    logger.info("Setting up robot model...")
    # Create robot model
    robot = Robot()
    
    logger.info("Setting up dynamics...")
    # Create dynamics
    dynamics = HybridDynamics(robot)
    
    logger.info("Setting up optimizer...")
    # Create optimizer
    optimizer = TrajectoryOptimizer(dynamics, N=50, dt=0.01)
    
    # Initial and final states
    x0 = np.zeros(robot.nq + robot.nv)
    xf = np.zeros(robot.nq + robot.nv)
    xf[0] = 0.5  # Desired final position
    
    # Swing parameters
    swing_params = {
        'num_swings': 1,
        'nodes': [50],
        'time_into_swing': 0.0,
        'apex': 0.2,
        'final_height': 0.0
    }
    
    logger.info("Solving optimization problem...")
    start_time = time.time()
    
    # Solve optimization problem
    solution = optimizer.solve(x0, xf, swing_params)
    
    end_time = time.time()
    total_time = end_time - start_time
    
    # Log solution results
    traj_logger.log_solution(
        success=solution['success'],
        final_cost=solution.get('cost', 0.0),
        total_time=total_time,
        num_iterations=50
    )
    
    if solution['success']:
        logger.info("Optimization successful!")
        
        # Plot results
        t = np.linspace(0, optimizer.dt * optimizer.N, optimizer.N + 1)
        
        plt.figure(figsize=(12, 8))
        
        # Plot positions
        plt.subplot(2, 1, 1)
        for i in range(robot.nq):
            plt.plot(t, solution['x'][i, :], label=f'q{i+1}')
        plt.xlabel('Time [s]')
        plt.ylabel('Position [rad]')
        plt.legend()
        plt.grid(True)
        
        # Plot velocities
        plt.subplot(2, 1, 2)
        for i in range(robot.nv):
            plt.plot(t, solution['x'][robot.nq + i, :], label=f'v{i+1}')
        plt.xlabel('Time [s]')
        plt.ylabel('Velocity [rad/s]')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()
        
        # Plot control inputs
        plt.figure(figsize=(12, 4))
        t_u = np.linspace(0, optimizer.dt * optimizer.N, optimizer.N)
        for i in range(robot.nj_act):
            plt.plot(t_u, solution['u'][i, :], label=f'u{i+1}')
        plt.xlabel('Time [s]')
        plt.ylabel('Control Input [Nm]')
        plt.legend()
        plt.grid(True)
        plt.show()
        
        # 3D visualization
        logger.info("Opening 3D visualization...")
        visualizer = RobotVisualizer(robot_model=robot.model)
        
        # Visualize the trajectory
        q_traj = solution['x'][:robot.nq, :]
        visualizer.visualize_trajectory(q_traj, dt=0.1)
        
        # Add some visualization elements
        visualizer.add_coordinate_frame("world_origin", np.zeros(3))
        visualizer.add_point("target", np.array([0.5, 0, 0]), 
                           color=(0, 1, 0), size=0.1)
        
        # Keep visualization open
        input("Press Enter to close visualization...")
        visualizer.close()
        
    else:
        logger.error("Optimization failed!")
    
    # Save optimization data
    traj_logger.save_data("optimization_results.json")
    logger.info("Optimization data saved to optimization_results.json")


if __name__ == "__main__":
    import time
    main() 