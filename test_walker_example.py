#!/usr/bin/env python3
"""
Test script for the 5-link walker example.
"""

import numpy as np
import time
from examples.five_link_walker import FiveLinkWalker


def test_walker_creation():
    """Test walker creation and setup."""
    print("Testing walker creation...")
    
    try:
        walker = FiveLinkWalker(timestep=0.05)
        print("✓ Walker created successfully")
        
        # Print robot DOF and joint names for debugging
        print(f"robot.nq = {walker.robot.nq}")
        print(f"robot.nv = {walker.robot.nv}")
        print(f"robot.joint_names = {list(walker.robot.model.names)}")
        print("robot.joints:")
        model = walker.robot.model
        for joint_id in range(model.njoints):
            joint_name = model.names[joint_id]
            joint_type = type(model.joints[joint_id]).__name__
            parent_id = model.parents[joint_id]
            parent_name = (model.names[parent_id] 
                          if parent_id < len(model.names) else 'N/A')
            print(f"  id: {joint_id}, name: {joint_name}, "
                  f"type: {joint_type}, parent: {parent_name}, "
                  f"nq: {model.joints[joint_id].nq}")
        
        # Test basic properties for Rabbit with planar floating base (8 DOF: 4 planar + 4 joints)
        assert walker.robot.nq == 8, f"Expected 8 DOF, got {walker.robot.nq}"
        assert walker.robot.nv == 7, f"Expected 7 velocities, got {walker.robot.nv}"
        print("✓ Robot dimensions correct")
        
        return True
        
    except Exception as e:
        print(f"✗ Walker creation failed: {e}")
        return False


def test_optimization_setup():
    """Test optimization problem setup."""
    print("\nTesting optimization setup...")
    
    try:
        walker = FiveLinkWalker(timestep=0.05)
        problem_data = walker.setup_optimization_problem()
        
        # Check problem data
        assert 'x0' in problem_data
        assert 'xf' in problem_data
        assert 'swing_params' in problem_data
        
        x0 = problem_data['x0']
        xf = problem_data['xf']
        
        assert len(x0) == walker.robot.nq + walker.robot.nv
        assert len(xf) == walker.robot.nq + walker.robot.nv
        
        print("✓ Optimization setup successful")
        return True
        
    except Exception as e:
        print(f"✗ Optimization setup failed: {e}")
        return False


def test_robot_dynamics():
    """Test robot dynamics."""
    print("\nTesting robot dynamics...")
    
    try:
        walker = FiveLinkWalker(timestep=0.05)
        
        # Test state
        q = np.zeros(walker.robot.nq)
        v = np.zeros(walker.robot.nv)
        u = np.zeros(walker.robot.nj_act)
        x = np.concatenate([q, v])
        
        # Test forward dynamics
        x_next = walker.robot.forward_dynamics(x, u)
        assert len(x_next) == len(x), "State dimension mismatch"
        
        print("✓ Robot dynamics working")
        return True
        
    except Exception as e:
        print(f"✗ Robot dynamics failed: {e}")
        return False


def test_visualization():
    """Test visualization setup."""
    print("\nTesting visualization...")
    
    try:
        from src.utils import RobotVisualizer
        
        # Create simple visualizer
        visualizer = RobotVisualizer()
        
        # Test basic visualization
        q_test = np.zeros(10)  # 10 DOF for walker
        visualizer.visualize_robot_config(q_test)
        
        # Test adding elements
        visualizer.add_point("test_point", np.array([0.5, 0, 0]))
        visualizer.add_coordinate_frame("test_frame", np.zeros(3))
        
        print("✓ Visualization working")
        print("  (Check your browser for the visualization)")
        
        # Close after a short delay
        time.sleep(2)
        try:
            visualizer.close()
        except Exception as close_error:
            print(f"  Warning: Could not close visualizer: {close_error}")
        
        return True
        
    except Exception as e:
        print(f"✗ Visualization failed: {e}")
        return False


def test_complete_workflow():
    """Test complete workflow (without solving)."""
    print("\nTesting complete workflow...")
    
    try:
        walker = FiveLinkWalker(timestep=0.05)
        
        # Setup problem
        problem_data = walker.setup_optimization_problem()
        
        # Test that we can access all components
        assert walker.robot is not None
        assert walker.dynamics is not None
        assert walker.optimizer is not None
        assert walker.traj_logger is not None
        
        print("✓ Complete workflow setup successful")
        return True
        
    except Exception as e:
        print(f"✗ Complete workflow failed: {e}")
        return False


def main():
    """Run all walker tests."""
    print("=== 5-Link Walker Example Tests ===\n")
    
    # Run all tests
    tests = [
        ("Walker Creation", test_walker_creation),
        ("Optimization Setup", test_optimization_setup),
        ("Robot Dynamics", test_robot_dynamics),
        ("Visualization", test_visualization),
        ("Complete Workflow", test_complete_workflow),
    ]
    
    results = {}
    for test_name, test_func in tests:
        results[test_name] = test_func()
    
    # Print results
    print("\n=== Test Results ===")
    for test_name, result in results.items():
        status = "✓" if result else "✗"
        print(f"{test_name}: {status}")
    
    # Summary
    passed = sum(results.values())
    total = len(results)
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n All walker tests passed!")
        print("\nTo run the complete walker example:")
        print("  python examples/five_link_walker.py")
        print("\nThis will:")
        print("  - Create a 5-link walker robot")
        print("  - Solve trajectory optimization")
        print("  - Show plots of the results")
        print("  - Open 3D visualization in Meshcat")
    else:
        print(f"\n {total - passed} test(s) failed. Please check the errors above.")


if __name__ == "__main__":
    main() 