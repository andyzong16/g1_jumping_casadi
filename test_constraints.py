#!/usr/bin/env python3
"""
Simple test case for constraint usage.
"""

import numpy as np
from src.constraints import StateConstraint, InputConstraint, DynamicsConstraint


class SimpleStateConstraint(StateConstraint):
    """Simple state constraint example."""
    
    def constraint_function(self, x, u, S):
        """Example: constrain x[0] to be within bounds."""
        return x[0]  # Return first state variable


class SimpleInputConstraint(InputConstraint):
    """Simple input constraint example."""
    
    def constraint_function(self, u):
        """Example: constrain input magnitude."""
        return np.linalg.norm(u)  # Return input magnitude


class SimpleDynamicsConstraint(DynamicsConstraint):
    """Simple dynamics constraint example."""
    
    def constraint_function(self, x_k, u, x_k_plus_1, S):
        """Example: simple dynamics constraint."""
        return x_k_plus_1[0] - x_k[0] - u[0] * S  # Simple integration


def test_constraints():
    """Test the constraint classes."""
    print("Testing Constraint Classes\n")
    
    # Test 1: Equality state constraint
    print("1. Testing equality state constraint:")
    state_eq = SimpleStateConstraint("state_eq", is_equality=True, lb=0.0, ub=0.0)
    print(f"   Name: {state_eq.name}")
    print(f"   Bounds: {state_eq.get_bounds()}")
    print(f"   Type: {state_eq.get_constraint_type()}")
    
    # Test evaluation
    x = np.array([0.1, 0.2])
    u = np.array([0.5])
    S = 0.1
    result = state_eq.evaluate(x, u, S)
    print(f"   Evaluation result: {result}")
    print(f"   Satisfies bounds: {state_eq.check_bounds(result)}")
    print()
    
    # Test 2: Inequality input constraint
    print("2. Testing inequality input constraint:")
    input_ineq = SimpleInputConstraint("input_ineq", is_equality=False, lb=0.0, ub=1.0)
    print(f"   Name: {input_ineq.name}")
    print(f"   Bounds: {input_ineq.get_bounds()}")
    print(f"   Type: {input_ineq.get_constraint_type()}")
    
    # Test evaluation
    u = np.array([0.3, 0.4])
    result = input_ineq.evaluate(u)
    print(f"   Input: {u}")
    print(f"   Evaluation result: {result}")
    print(f"   Satisfies bounds: {input_ineq.check_bounds(result)}")
    print()
    
    # Test 3: Dynamics constraint
    print("3. Testing dynamics constraint:")
    dyn_constraint = SimpleDynamicsConstraint("dynamics", is_equality=True, lb=0.0, ub=0.0)
    print(f"   Name: {dyn_constraint.name}")
    print(f"   Bounds: {dyn_constraint.get_bounds()}")
    print(f"   Type: {dyn_constraint.get_constraint_type()}")
    
    # Test evaluation
    x_k = np.array([1.0, 0.0])
    x_k_plus_1 = np.array([1.1, 0.0])
    u = np.array([1.0])
    S = 0.1
    result = dyn_constraint.evaluate(x_k, u, x_k_plus_1, S)
    print(f"   x_k: {x_k}")
    print(f"   x_k+1: {x_k_plus_1}")
    print(f"   u: {u}")
    print(f"   S: {S}")
    print(f"   Evaluation result: {result}")
    print(f"   Satisfies bounds: {dyn_constraint.check_bounds(result)}")
    print()
    
    # Test 4: Error handling
    print("4. Testing error handling:")
    try:
        # This should raise an error for inequality constraint without bounds
        bad_constraint = SimpleStateConstraint("bad", is_equality=False)
    except ValueError as e:
        print(f"   Expected error caught: {e}")
    
    try:
        # This should raise an error for equality constraint with different bounds
        bad_eq = SimpleStateConstraint("bad_eq", is_equality=True, lb=0.0, ub=1.0)
    except ValueError as e:
        print(f"   Expected error caught: {e}")


if __name__ == "__main__":
    test_constraints() 