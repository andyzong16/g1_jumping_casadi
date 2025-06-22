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
    Constrains the orientation of a specific frame in the robot model.
    Allows specifying which axes (roll, pitch, yaw) to constrain.
    Always returns direct orientation values, similar to FramePositionConstraint.
    """

    def __init__(self, name: str, robot: Robot, frame: str, index_key: Dict,
                 lb: np.ndarray = None, ub: np.ndarray = None,
                 axes: List[int] = None):
        """
        Args:
            name: The name of the constraint.
            robot: The robot model.
            frame: The name of the frame to constrain.
            index_key: Dictionary mapping variable names to their indices.
            lb: Lower bound for the constrained axes.
            ub: Upper bound for the constrained axes.
            axes: A list of indices (0 for roll, 1 for pitch, 2 for yaw) to constrain.
                  If None, all three axes are constrained.
        """
        self.robot = robot
        self.frame = frame
        self.axes = axes if axes is not None else [0, 1, 2]

        super().__init__(name=name, is_equality=False, lb=lb, ub=ub, index_key=index_key)
        
        if lb is not None and len(self.axes) != len(self.lower_bound):
             raise ValueError("The length of the lower bound must match the number of constrained axes.")
        if ub is not None and len(self.axes) != len(self.upper_bound):
            raise ValueError("The length of the upper bound must match the number of constrained axes.")

        self._build_casadi_function()

    def _build_casadi_function(self):
        """Pre-builds a CasADi function to improve performance."""
        nq = self.robot.model.nq
        q = ca.SX.sym("q", nq)

        frame_id = self.robot.get_frame_id(self.frame)

        # Update the forward kinematics
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        # Get the frame orientation
        frame_ori = self.robot.cdata.oMf[frame_id].rotation

        # Convert rotation matrix to euler angles
        euler_angles = matrix_to_rpy_symbolic(frame_ori)
        
        # Select the constrained axes
        active_orientation = euler_angles[self.axes]
        
        self.constraint = ca.Function(
            self.name, [q], [active_orientation],
            ['q'], ['active_orientation']
        )
        
    def constraint_function(self, x, S):
        """
        Calculates the orientation of the specified axes of the frame.
        Always returns direct orientation values (roll, pitch, yaw in radians).
        """
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        return self.constraint(q)
