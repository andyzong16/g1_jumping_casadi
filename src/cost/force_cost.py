from typing import Dict
import numpy as np

from src.cost.cost import Cost

class ForceCost(Cost):
    """Cost to regularize the force."""
    def __init__(self, name: str, frames: list[str],  weight: float = 1.0,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize the force cost."""
        super().__init__(name, weight, index_key, parameters)

        self.frames = frames

        # NOTE: Assume R is the same size for all the forces
        # Get the weight matrix R from parameters or use identity
        if parameters and "R" in parameters:
            self.R = parameters["R"]
        else:
            # Default to identity matrix if no R matrix provided
            frame = self.frames[0]
            f_size = self.index_key[frame][1] - self.index_key[frame][0]
            self.R = np.eye(f_size)

    def cost_function(self, x, u, S):
        """Compute quadratic cost on the forces."""
        cost = 0
        for frame in self.frames:
            F = u[self.index_key[frame][0]:self.index_key[frame][1]]

            cost += F.T @ self.R @ F
        return cost