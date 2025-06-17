#!/usr/bin/env python3
"""
Test just the optimization without plotting.
"""

import numpy as np
import time
from src.robot import Robot
from src.dynamics import HybridDynamics
from src.optimizer import TrajectoryOptimizer
from src.utils import TrajectoryLogger


def test_optimization():
    """Test the optimization without plotting."""
    print("Testing optimization...")
    
    # Create robot
    robot = Robot(urdf_path="rabbit.urdf", timestep=0.05, add_planar_floating_base=True)
    dynamics = HybridDynamics(robot)
    
    # Create optimizer with very small problem
    optimizer = TrajectoryOptimizer(dynamics, N=5, dt=0.01)  # Very small problem
    
    # Setup problem
    print("Setting up optimization problem...")
    
    # Initial state with extremely simple configuration
    x0 = np.zeros(robot.nq + robot.nv)
    x0[2] = 1.0  # cos(yaw) = 1
    x0[4:8] = [0.01, 0.01, 0.01, 0.01]  # Very small joint angles
    x0[8:15] = 0.0001  # Very small velocities
    
    # Final state - almost identical to initial
    xf = np.zeros(robot.nq + robot.nv)
    xf[0] = 0.001  # Very small x displacement
    xf[2] = 1.0  # cos(yaw) = 1
    xf[4:8] = [0.01, 0.01, 0.01, 0.01]  # Same joint angles
    xf[8:15] = 0.0001  # Very small velocities
    
    # Simple swing parameters
    swing_params = {
        'num_swings': 1,
        'nodes': [5],
        'time_into_swing': 0.0,
        'apex': 0.001,  # Very small apex
        'final_height': 0.0
    }
    
    print(f"Robot DOF: nq={robot.nq}, nv={robot.nv}, nj_act={robot.nj_act}")
    print(f"Initial state shape: {x0.shape}")
    print(f"Final state shape: {xf.shape}")
    
    # Solve optimization
    print("Solving optimization...")
    start_time = time.time()
    
    try:
        solution = optimizer.solve(x0, xf, swing_params)
        end_time = time.time()
        
        print(f"Optimization completed in {end_time - start_time:.3f}s")
        print(f"Success: {solution['success']}")
        
        if solution['success']:
            print("✓ Optimization successful!")
            print(f"Final cost: {solution.get('cost', 'N/A')}")
        else:
            print("✗ Optimization failed!")
            
        return solution
        
    except Exception as e:
        print(f"✗ Optimization error: {e}")
        return None


if __name__ == "__main__":
    test_optimization() 