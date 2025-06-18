from typing import Dict
import numpy as np

from src import InputConstraint


class TorqueLimitConstraint(InputConstraint):
    """Torque limit constraint."""

    def __init__(self, name: str, lb: np.array, ub: np.array, index_key: Dict):
        """Initialize the constraint."""
        super().__init__(name=name,
                         is_equality=False,
                         lb=lb,
                         ub=ub,
                         index_key=index_key)

    def evaluate_constraint(self, u):
        """Return the input to be bounded."""

        return u[self.index_key["tau"][0]:self.index_key["tau"][1]]
