import numpy as np

from src import InputConstraint


class TorqueLimitConstraint(InputConstraint):
    """Torque limit constraint."""

    def __init__(self, name: str, lb: np.array, ub: np.array):
        """Initialize the constraint."""
        super().__init__(name=name,
                         is_equality=False,
                         lb=lb,
                         ub=ub)


    def constraint_function(self, u):
        return u

