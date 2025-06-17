#!/usr/bin/env python3
"""
Debug script to find where NaN values are coming from in dynamics.
"""

import numpy as np
import casadi as ca
from src.robot import Robot

def debug_dynamics():
    """Debug the dynamics step by step."""
    print("Debugging dynamics...")
    
    # Create robot
    robot = Robot(urdf_path="rabbit.urdf", timestep=0.05, add_planar_floating_base=True)
    
    # Test state - try different valid configurations for planar floating base
    # Configuration: [x, y, cos(θ), sin(θ), joint1, joint2, joint3, joint4]
    configs_to_test = [
        np.array([0.0, 0.0, 1.0, 0.0, 0.1, 0.1, 0.1, 0.1]),  # θ = 0, non-zero joints
        np.array([0.0, 0.0, 0.707, 0.707, 0.1, 0.1, 0.1, 0.1]),  # θ = π/4, non-zero joints
        np.array([0.0, 0.0, 0.0, 1.0, 0.1, 0.1, 0.1, 0.1]),  # θ = π/2, non-zero joints
    ]
    
    for i, q_np in enumerate(configs_to_test):
        print(f"\nTesting configuration {i+1}: {q_np}")
        v_np = np.zeros(robot.nv)
        u_np = np.array([0.1, 0.1, 0.1, 0.1])  # Non-zero control
        
        print(f"Initial q: {q_np}")
        print(f"Initial v: {v_np}")
        print(f"Control u: {u_np}")
        
        # Test acceleration function with CasADi function
        try:
            # Use the CasADi function which expects symbolic inputs
            a = robot.pinocchio_casadi.acc_func(q_np, v_np, u_np)
            print(f"Acceleration: {a}")
            
            # Check for NaN in acceleration
            if np.any(np.isnan(a)):
                print("NaN detected in acceleration!")
                continue
            else:
                print("✓ Acceleration OK")
                
                # Test discrete dynamics
                qnext, vnext = robot.pinocchio_casadi.dyn_qv_fn_(q_np, v_np, u_np)
                print(f"qnext: {qnext}")
                print(f"vnext: {vnext}")
                
                if np.any(np.isnan(qnext)) or np.any(np.isnan(vnext)):
                    print("NaN detected in discrete dynamics!")
                else:
                    print("✓ Discrete dynamics working without NaN")
                    return True
                    
        except Exception as e:
            print(f"Failed: {e}")
            continue
    
    return False

if __name__ == "__main__":
    debug_dynamics() 