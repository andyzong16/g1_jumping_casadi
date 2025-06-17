#!/usr/bin/env python3
"""
Direct optimization test without using TrajectoryOptimizer class.
"""

import numpy as np
import casadi as ca
from src.robot import Robot
from src.dynamics import HybridDynamics


def test_direct_optimization():
    """Test direct optimization without the TrajectoryOptimizer class."""
    print("Testing direct optimization...")
    
    # Create robot
    robot = Robot(urdf_path="rabbit.urdf", timestep=0.05, 
                  add_planar_floating_base=True)
    dynamics = HybridDynamics(robot)
    
    print(f"Robot DOF: nq={robot.nq}, nv={robot.nv}, nj_act={robot.nj_act}")
    
    # Create optimization problem directly
    opti = ca.Opti()
    
    # Variables
    N = 5  # Very small problem
    X = opti.variable(robot.nq + robot.nv, N + 1)
    U = opti.variable(robot.nj_act, N)
    
    # Initial and final states
    x0 = np.zeros(robot.nq + robot.nv)
    x0[2] = 1.0  # cos(yaw) = 1
    x0[4:8] = [0.05, 0.05, 0.05, 0.05]  # Small joint angles
    x0[8:15] = 0.001  # Small velocities
    
    xf = np.zeros(robot.nq + robot.nv)
    xf[0] = 0.01  # Small x displacement
    xf[2] = 1.0  # cos(yaw) = 1
    xf[4:8] = [0.05, 0.05, 0.05, 0.05]  # Same joint angles
    xf[8:15] = 0.001  # Small velocities
    
    # Cost function
    cost = 0
    
    # Initial condition
    cost += 10 * ca.sumsqr(X[:, 0] - x0)
    
    # Final condition
    cost += 10 * ca.sumsqr(X[:, -1] - xf)
    
    # Control cost
    for k in range(N):
        cost += 0.1 * ca.sumsqr(U[:, k])
    
    # State cost
    for k in range(N + 1):
        cost += 0.01 * ca.sumsqr(X[:, k] - xf)
    
    # Dynamics constraints (try with actual dynamics)
    for k in range(N):
        # Skip dynamics constraints for now - just use smoothness
        cost += 1.0 * ca.sumsqr(X[:, k + 1] - X[:, k])
    
    opti.minimize(cost)
    
    # Bounds
    for k in range(N):
        opti.subject_to(opti.bounded(-5, U[:, k], 5))
    
    # Solve
    opti.solver('ipopt', {
        'ipopt.print_level': 0,
        'print_time': 0,
        'ipopt.sb': 'yes',
        'ipopt.max_iter': 100,
        'ipopt.tol': 1e-3
    })
    
    try:
        sol = opti.solve()
        print("✓ Direct optimization successful!")
        print(f"Final cost: {sol.value(cost)}")
        
        # Extract solution
        x_sol = sol.value(X)
        u_sol = sol.value(U)
        
        print(f"Solution shapes: x={x_sol.shape}, u={u_sol.shape}")
        
        return {
            'success': True,
            'x': x_sol,
            'u': u_sol,
            'cost': sol.value(cost)
        }
        
    except Exception as e:
        print(f"✗ Direct optimization failed: {e}")
        return {'success': False}


def main():
    """Run direct optimization test."""
    print("=== Direct Optimization Test ===\n")
    
    result = test_direct_optimization()
    
    if result['success']:
        print("\n✓ Optimization completed successfully!")
        print(f"Final cost: {result['cost']}")
    else:
        print("\n✗ Optimization failed!")


if __name__ == "__main__":
    main() 