from typing import Dict, List, Union
from src.constraints.base import StateConstraint
from src.robot import Robot
import numpy as np

class SingleJointVelLimitConstraints(StateConstraint):
    """Joint limits."""

    def __init__(self, name: str, robot: Robot, index_key: Dict, joint_idx: int, lb: np.ndarray = None, ub: np.ndarray = None):
        """Initialize the joint limits."""
        if robot.planar:
            raise ValueError("Planar robot not supported!")

        base_size = robot.FLOATING_VEL
        super().__init__(name=name,
                         is_equality=False,
                         lb=lb,
                         ub=ub,
                         index_key=index_key)

        self.robot = robot
        self.base_size = base_size
        self.joint_idx = joint_idx

    def constraint_function(self, x, S):
        """Return the joint positions to be constrainted."""
        return x[self.index_key["v"][0] + self.robot.FLOATING_VEL + self.joint_idx]