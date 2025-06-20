from typing import Dict
import numpy as np

from src.cost.cost import Cost
from src.robot import Robot

class VelocityCost(Cost):
    """Cost the regularizes velocity."""
    def __init__(self, name: str, robot: Robot, weight: float = 1.0,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize the velocity regularization."""
        super().__init__(name=name,
                         weight=weight,
                         index_key=index_key,
                         parameters=parameters)

        self.robot = robot

        # Get the weight matrix R from parameters or use identity
        if parameters and "R" in parameters:
            self.R = parameters["R"]
        else:
            # Default to identity matrix if no R matrix provided
            if self.robot.planar:
                self.R = np.eye(self.index_key["v"][1] - (self.index_key["v"][0] + self.robot.PLANAR_FLOATING_VEL))
            else:
                self.R = np.eye(self.index_key["v"][1] - (self.index_key["v"][0] + self.robot.FLOATING_VEL))


    def cost_function(self, x, u, S):
        """Compute quadratic cost on the velocity."""
        if self.robot.planar:
            v = x[self.index_key["v"][0] + self.robot.PLANAR_FLOATING_VEL:self.index_key["v"][1]]
        else:
            v = x[self.index_key["v"][0] + self.robot.FLOATING_VEL:self.index_key["v"][1]]

        return v.T @ self.R @ v
