#!/usr/bin/env python3
"""
Test script to verify the new PinocchioCasadi approach.
"""

import numpy as np
import casadi as ca
import pinocchio as pin


def test_pinocchio_casadi_class():
    """Test the PinocchioCasadi class."""
    print("Testing PinocchioCasadi class...")
    
    try:
        from src.pinocchio_casadi import PinocchioCasadi
        
        # Create a simple model
        model = pin.Model()
        joint_placement = pin.SE3.Identity()
        model.addJoint(0, pin.JointModelRZ(), joint_placement, "joint_0")
        model.appendBodyToJoint(0, pin.Inertia.Random(), pin.SE3.Identity())
        
        # Create PinocchioCasadi wrapper
        pin_casadi = PinocchioCasadi(model, timestep=0.05)
        
        # Test with numerical values
        q_test = np.array([0.5])
        v_test = np.array([0.1])
        u_test = np.array([0.0])
        x_test = np.concatenate([q_test, v_test])
        
        # Test forward dynamics
        x_next = pin_casadi.forward(x_test, u_test)
        print(f"✓ Forward dynamics working, x_next shape: {x_next.shape}")
        
        # Test acceleration function
        a = pin_casadi.acc_func(q_test, v_test, u_test)
        print(f"✓ Acceleration function working, a shape: {a.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ PinocchioCasadi test failed: {e}")
        return False


def test_robot_class():
    """Test the Robot class with new approach."""
    print("\nTesting Robot class...")
    
    try:
        from src.robot import Robot
        
        # Create robot
        robot = Robot(timestep=0.05)
        
        # Test with numerical values
        q_test = np.zeros(robot.nq)
        v_test = np.zeros(robot.nv)
        u_test = np.zeros(robot.nj_act)
        x_test = np.concatenate([q_test, v_test])
        
        # Test forward dynamics
        x_next = robot.forward_dynamics(x_test, u_test)
        print(f"✓ Robot forward dynamics working, x_next shape: {x_next.shape}")
        
        # Test mass matrix
        M = robot.mass_matrix(q_test)
        print(f"✓ Mass matrix working, M shape: {M.shape}")
        
        # Test gravity vector
        g = robot.gravity_vector(q_test)
        print(f"✓ Gravity vector working, g shape: {g.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Robot class test failed: {e}")
        return False


def test_dynamics_class():
    """Test the HybridDynamics class."""
    print("\nTesting HybridDynamics class...")
    
    try:
        from src.robot import Robot
        from src.dynamics import HybridDynamics
        
        # Create robot and dynamics
        robot = Robot(timestep=0.05)
        dynamics = HybridDynamics(robot)
        
        # Test with numerical values
        x_test = np.zeros(robot.nq + robot.nv)
        u_test = np.zeros(robot.nj_act)
        
        # Test continuous dynamics
        xdot = dynamics.continuous_dynamics(x_test, u_test)
        print(f"✓ Continuous dynamics working, xdot shape: {xdot.shape}")
        
        # Test discrete dynamics
        x_next = dynamics.discrete_dynamics(x_test, u_test, 0.05)
        print(f"✓ Discrete dynamics working, x_next shape: {x_next.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ HybridDynamics test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("=== New PinocchioCasadi Approach Test ===\n")
    
    # Test PinocchioCasadi class
    pin_ok = test_pinocchio_casadi_class()
    
    # Test Robot class
    robot_ok = test_robot_class()
    
    # Test Dynamics class
    dynamics_ok = test_dynamics_class()
    
    print("\n=== Test Results ===")
    print(f"PinocchioCasadi: {'✓' if pin_ok else '✗'}")
    print(f"Robot Class: {'✓' if robot_ok else '✗'}")
    print(f"HybridDynamics: {'✓' if dynamics_ok else '✗'}")
    
    if all([pin_ok, robot_ok, dynamics_ok]):
        print("\n All tests passed! New approach is working.")
        print("\nTo run the example:")
        print("  python examples/simple_hopper.py")
    else:
        print("\n Some tests failed. Please check the errors above.")


if __name__ == "__main__":
    main() 