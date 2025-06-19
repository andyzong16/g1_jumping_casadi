from typing import Dict
from src.constraints.constraints import StateConstraint
from src.robot import Robot
import numpy as np

class BaseLimitConstraints(StateConstraint):
    """Base limits."""

    def __init__(self, name: str, robot: Robot, index_key: Dict, lower_bound: np.ndarray, upper_bound: np.ndarray):
        """Initialize the joint limits."""
        if robot.planar:
            #convert the theta bound to sin(theta) and cos(theta) bounds

            sin_lb = min(np.sin(lower_bound[2]), np.sin(upper_bound[2]))
            sin_ub = max(np.sin(lower_bound[2]), np.sin(upper_bound[2]))
            cos_lb = min(np.cos(lower_bound[2]), np.cos(upper_bound[2]))
            cos_ub = max(np.cos(lower_bound[2]), np.cos(upper_bound[2]))
            theta_lb = np.array([cos_lb,sin_lb])
            theta_ub = np.array([cos_ub,sin_ub])
            lb = np.concatenate((lower_bound[:2], theta_lb))
            ub = np.concatenate((upper_bound[:2], theta_ub))
 
        else:
            lb = lower_bound
            ub = upper_bound

        super().__init__(name=name,
                         is_equality=False,
                         lb=lb,
                         ub=ub,
                         index_key=index_key)

        self.robot = robot

    def constraint_function(self, x, S):
        """Return the joint positions to be constrainted."""
        if self.robot.planar:
            return  x[self.index_key["q"][0]: self.index_key["q"][0] + self.robot.PLANAR_FLOATING_POS]
        else:
            return x[self.index_key["q"][0]: self.index_key["q"][0] + self.robot.FLOATING_POS]