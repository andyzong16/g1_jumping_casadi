#!/usr/bin/env python3
"""
Test with a fixed-base robot to isolate the planar floating base issue.
"""

import numpy as np
import casadi as ca
from src.robot import Robot


def test_fixed_base():
    """Test with a fixed-base robot."""
    print("Testing fixed-base robot...")
    
    # Create robot without floating base
    robot = Robot(urdf_path="rabbit.urdf", timestep=0.05, add_planar_floating_base=False)
    
    # Test state - try non-zero configuration
    q = np.array([0.0, 0.0, 1.0, 0.0, 0.1, 0.1, 0.1, 0.1])  # Non-zero joint angles
    v = np.zeros(robot.nv)
    u = np.array([0.1, 0.1, 0.1, 0.1])  # Non-zero torques
    
    print(f"Fixed base robot - nq: {robot.nq}, nv: {robot.nv}, nj_act: {robot.nj_act}")
    
    # Debug joint information
    print("Joint information:")
    for joint_id in range(robot.model.njoints):
        joint = robot.model.joints[joint_id]
        joint_name = robot.model.names[joint_id]
        joint_type = type(joint).__name__
        print(f"  Joint {joint_id}: {joint_name}, type: {joint_type}")
        if hasattr(joint, 'shortname'):
            print(f"    shortname: {joint.shortname()}")
    
    print(f"q: {q}")
    print(f"v: {v}")
    print(f"u: {u}")
    
    # Test acceleration function
    try:
        a = robot.pinocchio_casadi.acc_func(q, v, u)
        print(f"Acceleration: {a}")
        
        if np.any(np.isnan(a)):
            print("✗ NaN in acceleration")
            return False
        else:
            print("✓ Acceleration OK")
            
            # Test discrete dynamics
            qnext, vnext = robot.pinocchio_casadi.dyn_qv_fn_(q, v, u)
            print(f"qnext: {qnext}")
            print(f"vnext: {vnext}")
            
            if np.any(np.isnan(qnext)) or np.any(np.isnan(vnext)):
                print("✗ NaN in discrete dynamics")
                return False
            else:
                print("✓ Discrete dynamics working")
                return True
                
    except Exception as e:
        print(f"✗ Failed: {e}")
        return False


if __name__ == "__main__":
    test_fixed_base() 