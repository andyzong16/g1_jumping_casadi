# Domain and Constraint Management for Hybrid Trajectory Optimization
# 
# This module implements a structured approach to managing:
# - Domains: Continuous dynamics phases (swing, stance, flight, etc.)
# - Edges: Discrete transitions between domains (impacts, mode switches)
# - Constraints: Dynamics and state constraints associated with nodes
# - Nodes: Shooting nodes within each domain

from typing import Dict, List, Callable, Optional, Tuple
import numpy as np
from enum import Enum
from abc import ABC, abstractmethod


class ConstraintType(Enum):
    """Types of constraints that can be applied."""
    DYNAMICS = "dynamics"  # function signature (x_k, u, x_k+1, S) 
    # S is additional decision variable for time T, where T/N is effective discrete time step
    STATE = "state"  # function signature (x, u, S)
    INPUT = "input"  # function signature (u)
    AUXILIARY = "auxilary"  # function signature (S)
    ACCELERATIONS = "accelerations"  # function signature (x_k, u, x_k+1, S)
    KINEMATICS = "kinematics"   # function signature (x_k, u, x_k+1, S) size of only nq

class Constraint(ABC):
    """Abstract base class for constraints."""
    
    def __init__(self, name: str, is_equality: bool = True, lb: np.array = None, ub: np.array = None,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize constraint with name and parameters."""
        self.name = name
        self.parameters = parameters or {}
        self._is_equality = is_equality
        
        # Set bounds and validate them
        self.lower_bound = lb
        self.upper_bound = ub
        self._validate_bounds()
        
        self.constraint_type = self._get_constraint_type()

        self.index_key = index_key


    def _update_lower_bound(self, lb):
        self.lower_bound = lb
        self._validate_bounds()

    def _update_upper_bound(self, ub):
        self.upper_bound = ub
        self._validate_bounds()
        
    def _validate_bounds(self):
        """Validate and set bounds properly."""
        if self.is_equality:
            # For equality constraints, bounds should be the same
            if self.lower_bound is not None and self.upper_bound is not None:
                if not np.array_equal(self.lower_bound, self.upper_bound):
                    raise ValueError(f"Equality constraint '{self.name}' must have equal lower and upper bounds")
            elif self.lower_bound is not None:
                # If only lower bound is provided, set upper bound to same value
                self.upper_bound = self.lower_bound
            elif self.upper_bound is not None:
                # If only upper bound is provided, set lower bound to same value
                self.lower_bound = self.upper_bound
            else:
                # Default to zero for equality constraints
                self.lower_bound = 0.0
                self.upper_bound = 0.0
        else:
            # For inequality constraints, validate bounds
            if self.lower_bound is None and self.upper_bound is None:
                raise ValueError(f"Inequality constraint '{self.name}' must have at least one bound specified")
            
            if self.lower_bound is not None and self.upper_bound is not None:
                # Use numpy comparison for array-like objects
                if np.any(self.lower_bound > self.upper_bound):
                    raise ValueError(f"Lower bound cannot be greater than upper bound for constraint '{self.name}'")
    
    def check_bounds(self, value):
        """Check if a value satisfies the constraint bounds."""
        if self.is_equality:
            return abs(value - self.lower_bound) < 1e-10  # Small tolerance for equality
        else:
            if self.lower_bound is not None and value < self.lower_bound:
                return False
            if self.upper_bound is not None and value > self.upper_bound:
                return False
            return True
    
    def get_bounds(self) -> Tuple[float, float]:
        """Get the constraint bounds as a tuple (lower_bound, upper_bound)."""
        return self.lower_bound, self.upper_bound

    @abstractmethod
    def _get_constraint_type(self) -> ConstraintType:
        """Return the constraint type. Must be implemented by subclasses."""
        pass
    
    @abstractmethod
    def evaluate(self, *args):
        """Evaluate the constraint. Must be implemented by subclasses."""
        pass
    
    def get_constraint_type(self) -> ConstraintType:
        """Get the constraint type."""
        return self.constraint_type

    @property
    def is_equality(self):
        """Check if constraint is equality."""
        return self._is_equality



class StateConstraint(Constraint):
    """State constraint class with signature (x, u, S)."""
    
    def __init__(self, name: str, is_equality: bool = True, lb: np.array = None, ub: np.array = None,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize state constraint."""
        super().__init__(name, is_equality, lb, ub, index_key, parameters)
    
    def _get_constraint_type(self) -> ConstraintType:
        """Return state constraint type."""
        return ConstraintType.STATE
    
    @abstractmethod
    def constraint_function(self, x, S):
        """Constraint function for state constraint."""
        # Abstract method that needs to be implemented by subclasses
        pass
    
    def evaluate(self, x, S):
        """Evaluate state constraint: function(x, u, S)."""
        return self.constraint_function(x, S)


class InputConstraint(Constraint):
    """Input constraint class with signature (u)."""
    
    def __init__(self, name: str, is_equality: bool = True, lb: np.array = None, ub: np.array = None,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize input constraint."""
        super().__init__(name, is_equality, lb, ub, index_key, parameters)
    
    def _get_constraint_type(self) -> ConstraintType:
        """Return input constraint type."""
        return ConstraintType.INPUT
    
    @abstractmethod
    def constraint_function(self, u):
        """Constraint function for input constraint."""
        # Abstract method that needs to be implemented by subclasses
        pass

    def evaluate(self, u):
        """Evaluate input constraint: function(u)."""
        return self.constraint_function(u)

class AuxiliaryConstraint(Constraint):
    """Auxiliary constraint class with signature (x, S)."""

    def __init__(self, name: str, is_equality: bool = True, lb: np.array = None, ub: np.array = None,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize auxiliary constraint."""
        super().__init__(name, is_equality, lb, ub, index_key, parameters)

    def _get_constraint_type(self) -> ConstraintType:
        """Return auxiliary constraint type."""
        return ConstraintType.AUXILIARY

    @abstractmethod
    def constraint_function(self, x, u, S, i, *args):
        """Constraint function for auxiliary constraint."""
        pass

    def evaluate(self, x, u, S, i, *args):
        """Evaluate auxiliary constraint: function(x, u, S, i)."""
        return self.constraint_function(x, u, S, i, *args)
