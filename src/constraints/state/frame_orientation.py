from typing import Dict, List

import casadi as ca
import pinocchio.casadi as cpin
import pinocchio as pin
from src.constraints.base import StateConstraint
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
    """
    Constrains the orientation of a specific frame to a desired orientation.
    Allows specifying which axes (roll, pitch, yaw) to constrain.
    """

    def __init__(self, name: str, robot: Robot, frame: str, index_key: Dict,
                 desired_ori: np.ndarray, axes: List[int] = None):
        """
        Args:
            name: The name of the constraint.
            robot: The robot model.
            frame: The name of the frame to constrain.
            index_key: Dictionary mapping variable names to their indices.
            desired_ori: The desired orientation as a 3x3 rotation matrix.
            axes: A list of indices (0 for roll, 1 for pitch, 2 for yaw) to constrain.
                  If None, all three axes are constrained.
        """
        self.axes = axes if axes is not None else [0, 1, 2]
        num_axes = len(self.axes)

        super().__init__(name=name, is_equality=True, lb=np.zeros(num_axes), ub=np.zeros(num_axes), index_key=index_key)

        self.robot = robot
        self.frame = frame
        self.desired_ori = desired_ori
        self.desired_ori_casadi = ca.DM(self.desired_ori)

        self._build_casadi_function()

    def _build_casadi_function(self):
        """Pre-builds a CasADi function to improve performance."""
        nq = self.robot.model.nq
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

        # Select the constrained axes
        constrained_error = err[self.axes]

        self.constraint = ca.Function(
            self.name, [q], [constrained_error],
            ['q'], ['constrained_error']
        )
        
    def constraint_function(self, x, S):
        """
        Calculates the orientation error for the specified axes.
        """
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        return self.constraint(q)
