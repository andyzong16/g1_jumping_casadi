#!/usr/bin/env python3
"""
Test script to verify Pinocchio's CasADi integration.
"""

import numpy as np
import casadi as ca
import pinocchio as pin


def test_pinocchio_casadi():
    """Test Pinocchio's CasADi integration."""
    print("Testing Pinocchio CasADi integration...")
    
    try:
        # Create a simple model
        model = pin.Model()
        joint_placement = pin.SE3.Identity()
        model.addJoint(0, pin.JointModelRZ(), joint_placement, "joint_0")
        model.appendBodyToJoint(0, pin.Inertia.Random(), pin.SE3.Identity())
        
        data = model.createData()
        
        # Create symbolic variables
        q_casadi = ca.SX.sym('q', 1)
        v_casadi = ca.SX.sym('v', 1)
        
        # Test CasADi functions
        # Forward kinematics
        fk_func = pin.casadi.Function('fk', [q_casadi], 
                                    [pin.casadi.computeForwardKinematics(model, data, q_casadi)])
        
        # Mass matrix
        M_func = pin.casadi.Function('M', [q_casadi], 
                                   [pin.casadi.crba(model, data, q_casadi)])
        
        # Gravity
        g_func = pin.casadi.Function('g', [q_casadi], 
                                   [pin.casadi.computeGeneralizedGravity(model, data, q_casadi)])
        
        # Test with numerical values
        q_test = np.array([0.5])
        v_test = np.array([0.1])
        
        fk_result = fk_func(q_test)
        M_result = M_func(q_test)
        g_result = g_func(q_test)
        
        print("✓ Pinocchio CasADi functions created successfully")
        print(f"  FK result shape: {fk_result.shape}")
        print(f"  Mass matrix shape: {M_result.shape}")
        print(f"  Gravity vector shape: {g_result.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Pinocchio CasADi test failed: {e}")
        return False


def test_robot_class():
    """Test the Robot class with Pinocchio CasADi."""
    print("\nTesting Robot class...")
    
    try:
        from src.robot import Robot
        
        # Create robot
        robot = Robot()
        
        # Test with CasADi variables
        q_casadi = ca.SX.sym('q', robot.nq)
        v_casadi = ca.SX.sym('v', robot.nv)
        
        # Test mass matrix
        M = robot.mass_matrix(q_casadi)
        print(f"✓ Mass matrix shape: {M.shape}")
        
        # Test gravity vector
        g = robot.gravity_vector(q_casadi)
        print(f"✓ Gravity vector shape: {g.shape}")
        
        # Test with numerical values
        q_test = np.zeros(robot.nq)
        M_num = robot.mass_matrix(q_test)
        g_num = robot.gravity_vector(q_test)
        
        print(f"✓ Numerical evaluation successful")
        print(f"  M shape: {M_num.shape}")
        print(f"  g shape: {g_num.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Robot class test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("=== Pinocchio CasADi Integration Test ===\n")
    
    # Test Pinocchio CasADi
    pin_ok = test_pinocchio_casadi()
    
    # Test Robot class
    robot_ok = test_robot_class()
    
    print("\n=== Test Results ===")
    print(f"Pinocchio CasADi: {'✓' if pin_ok else '✗'}")
    print(f"Robot Class: {'✓' if robot_ok else '✗'}")
    
    if all([pin_ok, robot_ok]):
        print("\n🎉 All tests passed! Pinocchio CasADi integration is working.")
        print("\nTo run the example:")
        print("  python examples/simple_hopper.py")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")


if __name__ == "__main__":
    main() 