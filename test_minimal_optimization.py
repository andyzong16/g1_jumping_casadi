#!/usr/bin/env python3
"""
Minimal optimization test to isolate the issue.
"""

import numpy as np
import casadi as ca


def test_minimal_optimization():
    """Test a minimal optimization problem without dynamics."""
    print("Testing minimal optimization...")
    
    # Create a simple optimization problem
    opti = ca.Opti()
    
    # Variables
    nq = 8
    nv = 7
    nj_act = 4
    N = 5  # Very small problem
    
    X = opti.variable(nq + nv, N + 1)
    U = opti.variable(nj_act, N)
    
    # Simple cost function
    cost = 0
    
    # Initial condition
    x0 = np.zeros(nq + nv)
    x0[2] = 1.0  # cos(yaw) = 1
    x0[4:8] = [0.1, 0.1, 0.1, 0.1]  # Small joint angles
    x0[8:15] = 0.01  # Small velocities
    
    # Final condition
    xf = np.zeros(nq + nv)
    xf[0] = 0.1  # Small x displacement
    xf[2] = 1.0  # cos(yaw) = 1
    xf[4:8] = [0.1, 0.1, 0.1, 0.1]  # Same joint angles
    xf[8:15] = 0.01  # Small velocities
    
    # Soft constraints
    cost += 10 * ca.sumsqr(X[:, 0] - x0)
    cost += 10 * ca.sumsqr(X[:, -1] - xf)
    
    # Control cost
    for k in range(N):
        cost += 0.1 * ca.sumsqr(U[:, k])
    
    # State cost
    for k in range(N + 1):
        cost += 0.01 * ca.sumsqr(X[:, k] - xf)
    
    opti.minimize(cost)
    
    # Simple bounds
    for k in range(N):
        opti.subject_to(opti.bounded(-10, U[:, k], 10))
    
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
        print("✓ Minimal optimization successful!")
        print(f"Final cost: {sol.value(cost)}")
        return True
    except Exception as e:
        print(f"✗ Minimal optimization failed: {e}")
        return False


def test_dynamics_only():
    """Test just the dynamics without optimization."""
    print("\nTesting dynamics only...")
    
    try:
        from src.robot import Robot
        from src.dynamics import HybridDynamics
        
        # Create robot
        robot = Robot(urdf_path="rabbit.urdf", timestep=0.05, 
                      add_planar_floating_base=True)
        dynamics = HybridDynamics(robot)
        
        # Test multiple dynamics evaluations
        for i in range(10):
            q = np.array([0.0, 0.0, 1.0, 0.0, 0.1, 0.1, 0.1, 0.1])
            v = np.array([0.01, 0.0, 0.0, 0.01, 0.01, 0.01, 0.01])
            u = np.array([0.1, 0.1, 0.1, 0.1])
            x = np.concatenate([q, v])
            
            x_next = dynamics.discrete_dynamics(x, u, 0.05)
            
            if np.any(np.isnan(x_next)):
                print(f"✗ NaN detected in dynamics at iteration {i}")
                return False
        
        print("✓ Dynamics working consistently!")
        return True
        
    except Exception as e:
        print(f"✗ Dynamics test failed: {e}")
        return False


def main():
    """Run minimal tests."""
    print("=== Minimal Optimization Test ===\n")
    
    # Test minimal optimization
    opt_ok = test_minimal_optimization()
    
    # Test dynamics
    dyn_ok = test_dynamics_only()
    
    print(f"\nResults:")
    print(f"Minimal Optimization: {'✓' if opt_ok else '✗'}")
    print(f"Dynamics Only: {'✓' if dyn_ok else '✗'}")


if __name__ == "__main__":
    main() 