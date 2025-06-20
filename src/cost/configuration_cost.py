from typing import Dict
from src.cost.cost import Cost
import numpy as np


class ConfigurationCost(Cost):
    """Cost that penalizes deviation from a given configuration."""

    def __init__(self, name: str, q_goal: np.array, weight: float = 1.0,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize the configuration cost"""
        super().__init__(name=name,
                         weight=weight,
                         index_key=index_key,
                         parameters=parameters)

        self.q_goal = q_goal

        # Get the weight matrix R from parameters or use identity
        if parameters and "R" in parameters:
            self.R = parameters["R"]
        else:
            # Default to identity matrix if no R matrix provided
            self.R = np.eye(self.index_key["q"][1] - self.index_key["q"][0])

    def cost_function(self, x, u, S):
        """Compute the quadratic cost on the configuration."""
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        err = (q - self.q_goal)

        return err.T @ self.R @ err
