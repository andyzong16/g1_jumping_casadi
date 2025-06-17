#!/usr/bin/env python3
"""
Simple test to debug optimization issues.
"""

import numpy as np
import casadi as ca
from src.robot import Robot
from src.dynamics import HybridDynamics
from src.optimizer import TrajectoryOptimizer

def test_dynamics():
    """Test if dynamics are working correctly."""
    print("Testing dynamics...")
    
    # Create robot
    robot = Robot(urdf_path="rabbit.urdf", timestep=0.05, add_planar_floating_base=True)
    dynamics = HybridDynamics(robot)
    
    # Test state
    q = np.array([0.0, 0.0, 1.0, 0.0, 0.1, 0.1, 0.1, 0.1])  # Non-zero config
    v = np.array([0.01, 0.0, 0.0, 0.01, 0.01, 0.01, 0.01])  # Non-zero velocities
    u = np.array([0.1, 0.1, 0.1, 0.1])  # Non-zero control
    x = np.concatenate([q, v])
    
    print(f"Robot DOF: nq={robot.nq}, nv={robot.nv}, nj_act={robot.nj_act}")
    print(f"State shape: {x.shape}")
    print(f"Control shape: {u.shape}")
    
    # Test forward dynamics
    try:
        x_next = dynamics.discrete_dynamics(x, u, 0.05)
        print(f"✓ Dynamics working, x_next shape: {x_next.shape}")
        print(f"x_next values: {x_next}")
        return True
    except Exception as e:
        print(f"✗ Dynamics failed: {e}")
        return False

def test_simple_optimization():
    """Test a very simple optimization problem."""
    print("\nTesting simple optimization...")
    
    # Create robot and optimizer
    robot = Robot(urdf_path="rabbit.urdf", timestep=0.05, add_planar_floating_base=True)
    dynamics = HybridDynamics(robot)
    optimizer = TrajectoryOptimizer(dynamics, N=10, dt=0.05)  # Small problem
    
    # Simple initial and final states
    x0 = np.zeros(robot.nq + robot.nv)
    x0[2] = 1.0  # cos(yaw) = 1
    x0[4:8] = [0.1, 0.1, 0.1, 0.1]  # Small joint angles
    x0[8:15] = 0.01  # Small velocities
    
    xf = np.zeros(robot.nq + robot.nv)
    xf[0] = 0.1  # Small x displacement
    xf[2] = 1.0  # cos(yaw) = 1
    xf[4:8] = [0.1, 0.1, 0.1, 0.1]  # Same joint angles
    xf[8:15] = 0.01  # Small velocities
    
    swing_params = {
        'num_swings': 1,
        'nodes': [10],
        'time_into_swing': 0.0,
        'apex': 0.05,
        'final_height': 0.0
    }
    
    try:
        solution = optimizer.solve(x0, xf, swing_params)
        print(f"✓ Simple optimization works: {solution['success']}")
        return True
    except Exception as e:
        print(f"✗ Simple optimization failed: {e}")
        return False

def main():
    """Run tests."""
    print("=== Simple Optimization Debug Test ===\n")
    
    # Test dynamics
    dynamics_ok = test_dynamics()
    
    # Test simple optimization
    opt_ok = test_simple_optimization()
    
    print(f"\nResults:")
    print(f"Dynamics: {'✓' if dynamics_ok else '✗'}")
    print(f"Simple Optimization: {'✓' if opt_ok else '✗'}")

if __name__ == "__main__":
    main() 