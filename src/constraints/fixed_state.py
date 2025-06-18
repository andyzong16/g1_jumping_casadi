import numpy as np

from src import StateConstraint

class FixedStateConstraint(StateConstraint):
    """A fixed state constraint. For example, this can be used for fix an initial or final condition."""

    def __init__(self, name: str, x0):
        """Initialize the fixed state constraint."""
        super().__init__(name=name,
                         is_equality=False,
                         lb=np.zeros(x0.shape),
                         ub=np.zeros(x0.shape))

        self.x0 = x0

    def constraint_function(self, x, S):
        """Return the difference in the state."""
        return x - self.x0