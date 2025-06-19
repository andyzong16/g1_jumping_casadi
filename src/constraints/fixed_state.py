import numpy as np

from src.constraints.constraints import StateConstraint

class FixedStateConstraint(StateConstraint):
    """A fixed state constraint. For example, this can be used for fix an initial or final condition."""

    def __init__(self, name: str, x0, index_key):
        """Initialize the fixed state constraint."""
        super().__init__(name=name,
                         is_equality=False,
                         lb=np.zeros(x0.shape),
                         ub=np.zeros(x0.shape),
                         index_key=index_key)

        self.x0 = x0

    def constraint_function(self, x, S):
        """Return the difference in the state."""
        return x[self.index_key["q"][0]:self.index_key["q"][1]] - self.x0