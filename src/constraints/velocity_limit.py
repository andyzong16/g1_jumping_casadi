from typing import Dict
import numpy as np
from src.constraints.constraints import StateConstraint
from src.robot import Robot


class VelocityLimitConstraint(StateConstraint):
    """Velocity limit constraint."""

    def __init__(self, name: str, robot: Robot, lb: np.array, ub: np.array, index_key: Dict):
        """Initialize the velocity limit constraint."""
        super().__init__(name=name,
                         is_equality=False,
                         lb=lb,
                         ub=ub,
                         index_key=index_key)

        self.robot = robot

    def constraint_function(self, x, S):
        """Return the velocities to be constrained."""
        if self.robot.planar:
            return x[self.index_key["v"][0] + self.robot.PLANAR_FLOATING_VEL:self.index_key["v"][1]]
        else:
            return x[self.index_key["v"][0] + self.robot.FLOATING_VEL:self.index_key["v"][1]]