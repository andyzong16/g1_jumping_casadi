from typing import Dict

import casadi as ca
import pinocchio.casadi as cpin
import pinocchio as pin
from src.constraints.constraints import StateConstraint
from src.robot import Robot
import numpy as np


def matrix_to_rpy_symbolic(R: ca.SX) -> ca.SX:
    """
    Symbolic conversion from rotation matrix to XYZ Euler angles.
    
    Args:
        R: CasADi SX 3x3 rotation matrix

    Returns:
        roll, pitch, yaw as CasADi SX vector (shape (3,))
    """
    roll  = ca.atan2(R[2,1], R[2,2])
    pitch = ca.asin(-R[2,0])
    yaw   = ca.atan2(R[1,0], R[0,0])
    return ca.vertcat(roll, pitch, yaw)


class FrameOrientationConstraint(StateConstraint):
    """Frame orientation constraint."""

    def __init__(self, name: str, robot: Robot, frame: str, 
                 index_key: Dict, desired_ori: np.ndarray):
        """Initialize the holonomic constraint."""
        super().__init__(name=name,
                         is_equality=True,
                         lb=0,
                         ub=0,
                         index_key=index_key)

        self.frame = frame
        self.robot = robot
        self.desired_ori = desired_ori
        self.constraint = None

        self.create_constraint()

    def create_constraint(self):
        """Create the casadi function for the constraint."""
        nq = self.robot.model.nq
        nv = self.robot.model.nv

        q = ca.SX.sym("q", nq)

        frame_id = self.robot.get_frame_id(self.frame)

        # Update the forward kinematics
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        # Get the frame velocity
        # cpin.frameforwardkinematics(self.robot.cmodel, self.robot.cdata, q, v)
        frame_ori = self.robot.cdata.oMf[frame_id].rotation

        # need to convert rotation matrix to euler angles
        euler_angles = matrix_to_rpy_symbolic(frame_ori)


        err = euler_angles - self.desired_ori


        self.constraint = ca.Function(
            self.name + "_orientation_constraint", 
            [q], [err],
            ["q"], ["err"]
        )

    def constraint_function(self, x, S):
        """Call the constraint function."""
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        return self.constraint(q)
