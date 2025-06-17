#!/usr/bin/env python3
"""
Test with a simple robot model to isolate the issue.
"""

import numpy as np
import pinocchio as pin
import pinocchio.casadi as cpin
import casadi as ca

def test_simple_robot():
    """Test with a simple robot model."""
    print("Testing simple robot model...")
    
    # Create a simple 2-DOF robot
    model = pin.Model()
    
    # Add a fixed base
    model.addJoint(0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), "base")
    
    # Add two revolute joints
    joint_placement = pin.SE3.Identity()
    joint_placement.translation = np.array([0, 0, 1])
    model.addJoint(1, pin.JointModelRX(), joint_placement, "joint1")
    
    joint_placement = pin.SE3.Identity()
    joint_placement.translation = np.array([0, 0, 1])
    model.addJoint(2, pin.JointModelRX(), joint_placement, "joint2")
    
    # Add a body at the end
    model.appendBodyToJoint(2, pin.Inertia.Random(), pin.SE3.Identity())
    
    # Create CasADi model
    cmodel = cpin.Model(model)
    cdata = cmodel.createData()
    
    # Test configuration
    q = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0])  # 7 for free flyer + 2 joints
    v = np.zeros(9)  # 6 for free flyer + 2 joints
    u = np.array([1.0, 1.0])  # 2 actuated joints
    
    print(f"Model nq: {model.nq}, nv: {model.nv}")
    print(f"q shape: {q.shape}, v shape: {v.shape}, u shape: {u.shape}")
    
    # Test mass matrix
    try:
        M = cpin.crba(cmodel, cdata, q)
        print(f"Mass matrix shape: {M.shape}")
        print(f"Mass matrix det: {np.linalg.det(M)}")
        print("✓ Mass matrix computation OK")
    except Exception as e:
        print(f"✗ Mass matrix failed: {e}")
        return False
    
    # Test ABA
    try:
        a = cpin.aba(cmodel, cdata, q, v, u)
        print(f"Acceleration: {a}")
        if np.any(np.isnan(a)):
            print("✗ NaN in acceleration")
            return False
        else:
            print("✓ ABA working")
            return True
    except Exception as e:
        print(f"✗ ABA failed: {e}")
        return False

if __name__ == "__main__":
    test_simple_robot() 