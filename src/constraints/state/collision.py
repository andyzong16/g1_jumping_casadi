import math
from typing import Dict

from src.constraints.base import StateConstraint
from src.robot import Robot
import casadi as ca
import pinocchio.casadi as cpin


class CollisionConstraint(StateConstraint):
    """Base limits."""

    def __init__(self, name: str, robot: Robot, index_key: Dict, frames: list[str], radius: float):
        """Initialize the joint limits."""
        if len(frames) != 2:
            raise ValueError("Collision constraint requires exactly two frames!")

        super().__init__(name=name,
                         is_equality=False,
                         lb=0,
                         ub=math.inf,
                         index_key=index_key)

        self.robot = robot
        self.frames = frames
        self.radius = radius
        self.constraint = None

        self.create_constraint()

    def create_constraint(self):
        """Create the constraint."""
        nq = self.robot.model.nq

        q = ca.SX.sym("q", nq)

        # Get each frame's positions
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        frame1_id = self.robot.get_frame_id(self.frames[0])
        frame2_id = self.robot.get_frame_id(self.frames[1])

        if frame1_id == len(self.robot.cmodel.frames):
            raise ValueError(f"Invalid frame: {self.frames[0]}")

        if frame2_id == len(self.robot.cmodel.frames):
            raise ValueError(f"Invalid frame: {self.frames[1]}")

        # print(f"frame1: {frame1_id}, frame2: {frame2_id}")

        frame1_pos = self.robot.cdata.oMf[frame1_id].translation
        frame2_pos = self.robot.cdata.oMf[frame2_id].translation

        # Compute the distance between each frame
        frame_dist = ca.norm_2(frame2_pos - frame1_pos)

        err = frame_dist - 2*self.radius

        # Compute the constraint violation
        self.constraint = ca.Function(self.name + "_collision_constraint", [q], [err],
                                      ["q"], ["err"])

    def constraint_function(self, x, S):
        """Return the joint positions to be constrainted."""
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]

        return self.constraint(q)