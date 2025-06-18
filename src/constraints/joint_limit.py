from typing import Dict
from src import StateConstraint, Robot


class JointLimitConstraints(StateConstraint):
    """Joint limits."""

    def __init__(self, name: str, robot: Robot, index_key: Dict):
        """Initialize the joint limits."""
        base_size = robot.PLANAR_FLOATING_VEL if robot.planar else robot.FLOATING_VEL
        super().__init__(name=name,
                         is_equality=False,
                         lb=robot.model.lowerPosition[base_size:],
                         ub=robot.model.upperPosition[base_size:],
                         index_key=index_key)

        self.robot = robot

    def constraint_function(self, x, S):
        """Return the joint positions to be constrainted."""
        if self.robot.planar:
            return x[self.index_key["q"][0] + self.robot.PLANAR_FLOATING_POS:self.index_key["q"][1]]
        else:
            return x[self.index_key["q"][0] + self.robot.FLOATING_POS:self.index_key["q"][1]]