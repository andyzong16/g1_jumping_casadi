from typing import Dict

import casadi as ca
import pinocchio as pin
import numpy as np

from src.constraints.base import StateConstraint
from src.robot import Robot


class UnilateralConstraint(StateConstraint):
    """Unilateral constraint."""

    def __init__(self, name: str, robot: Robot, frame: str, index_key: Dict):
        """Initialize the unilateral constraint."""
        super().__init__(name=name,
                         is_equality=True,
                         lb=0,
                         ub=np.inf,
                         index_key=index_key)

        self.frame = frame
        self.robot = robot

        self.constraint = None

        self.create_constraint()

    def create_constraint(self):
        """Create the casadi function for the constraint."""
        nq = self.robot.model.nq
        nv = self.robot.model.nv

        q = ca.SX.sym("q", nq)
        v = ca.SX.sym("v", nv)

        frame_id = self.robot.get_frame_id(self.frame)

        # Update the forward kinematics
        pin.forwardKinematics(self.robot.model, self.robot.data, q, v)

        # Get the frame velocity
        frame_vel = pin.getFrameVelocity(self.robot.model, self.robot.data, frame_id, pin.LOCAL)

        # Setup the constraint
        self.constraint = ca.Function(self.name + "_unilateral_constraint", [q, v], [frame_vel.linear],
                                      ["q", "v"], ["frame_vel"])

    def constraint_function(self, x, S):
        """Call the constraint function."""
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        v = x[self.index_key["v"][0]:self.index_key["v"][1]]
        return self.constraint(q, v)