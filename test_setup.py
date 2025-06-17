#!/usr/bin/env python3
"""
Test script to verify that all packages are working correctly.
"""

def test_imports():
    """Test that all required packages can be imported."""
    print("Testing imports...")
    
    try:
        import numpy as np
        print("✓ NumPy imported successfully")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
        
    try:
        import casadi as ca
        print("✓ CasADi imported successfully")
    except ImportError as e:
        print(f"✗ CasADi import failed: {e}")
        return False
        
    try:
        import pinocchio as pin
        print("✓ Pinocchio imported successfully")
    except ImportError as e:
        print(f"✗ Pinocchio import failed: {e}")
        return False
        
    try:
        import meshcat
        print("✓ Meshcat imported successfully")
    except ImportError as e:
        print(f"✗ Meshcat import failed: {e}")
        return False
        
    try:
        import matplotlib.pyplot as plt
        print("✓ Matplotlib imported successfully")
    except ImportError as e:
        print(f"✗ Matplotlib import failed: {e}")
        return False
        
    return True


def test_pinocchio():
    """Test Pinocchio functionality."""
    print("\nTesting Pinocchio...")
    
    try:
        import pinocchio as pin
        
        # Create a simple model
        model = pin.Model()
        joint_placement = pin.SE3.Identity()
        joint_id = model.addJoint(0, pin.JointModelRZ(), joint_placement, "joint_0")
        model.appendBodyToJoint(0, pin.Inertia.Random(), pin.SE3.Identity())
        
        data = model.createData()
        
        # Test forward kinematics
        q = np.array([0.5])
        pin.computeForwardKinematics(model, data, q)
        
        print("✓ Pinocchio model creation and FK working")
        return True
        
    except Exception as e:
        print(f"✗ Pinocchio test failed: {e}")
        return False


def test_casadi():
    """Test CasADi functionality."""
    print("\nTesting CasADi...")
    
    try:
        import casadi as ca
        
        # Create a simple optimization problem
        x = ca.SX.sym('x', 2)
        f = ca.sumsqr(x)
        
        opti = ca.Opti()
        opti.minimize(f)
        opti.subject_to(x[0] >= 0)
        opti.subject_to(x[1] >= 0)
        
        opti.solver('ipopt')
        
        print("✓ CasADi optimization setup working")
        return True
        
    except Exception as e:
        print(f"✗ CasADi test failed: {e}")
        return False


def test_meshcat():
    """Test Meshcat functionality."""
    print("\nTesting Meshcat...")
    
    try:
        import meshcat
        import meshcat.geometry as g
        
        # Create visualizer
        vis = meshcat.Visualizer()
        vis.open()
        
        # Add a simple object
        sphere = g.Sphere(0.1)
        material = g.MeshLambertMaterial(color=0x00ff00)
        vis["test_sphere"].set_object(sphere, material)
        
        print("✓ Meshcat visualization working")
        print("  (Check your browser for the visualization)")
        
        # Close after a short delay
        import time
        time.sleep(2)
        vis.close()
        
        return True
        
    except Exception as e:
        print(f"✗ Meshcat test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("=== TrajOpt Setup Test ===\n")
    
    # Test imports
    if not test_imports():
        print("\n❌ Import tests failed!")
        return
        
    # Test functionality
    pin_ok = test_pinocchio()
    casadi_ok = test_casadi()
    meshcat_ok = test_meshcat()
    
    print("\n=== Test Results ===")
    print(f"Pinocchio: {'✓' if pin_ok else '✗'}")
    print(f"CasADi: {'✓' if casadi_ok else '✗'}")
    print(f"Meshcat: {'✓' if meshcat_ok else '✗'}")
    
    if all([pin_ok, casadi_ok, meshcat_ok]):
        print("\n🎉 All tests passed! Your setup is ready.")
        print("\nTo run the example:")
        print("  python examples/simple_hopper.py")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")


if __name__ == "__main__":
    main() 