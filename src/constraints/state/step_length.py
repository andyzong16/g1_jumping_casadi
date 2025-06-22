from typing import Dict, List
import numpy as np
import casadi as ca
import pinocchio as pin
import pinocchio.casadi as cpin
from src.constraints.base import StateConstraint
from src.robot import Robot


class StepLengthConstraint(StateConstraint):
    """
    Constrains the relative position (difference) between two frames in the robot model.
    Allows specifying which axes (x, y, z) to constrain.
    Useful for step length, step width, or any relative positioning constraints.
    """

    def __init__(self, name: str, robot: Robot, frame1: str, frame2: str, index_key: Dict,
                 lb: np.ndarray = None, ub: np.ndarray = None,
                 axes: List[int] = None):
        """
        Args:
            name: Name of the constraint.
            robot: The robot model.
            frame1: The name of the first frame (reference frame).
            frame2: The name of the second frame (target frame).
            index_key: Dictionary mapping variable names to their indices.
            lb: Lower bound for the constrained axes.
            ub: Upper bound for the constrained axes.
            axes: A list of indices (0 for x, 1 for y, 2 for z) to constrain.
                  If None, all axes are constrained.
        """
        self.robot = robot
        self.frame1 = frame1
        self.frame2 = frame2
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

        frame_id1 = self.robot.get_frame_id(self.frame1)
        frame_id2 = self.robot.get_frame_id(self.frame2)

        # Update the forward kinematics
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        # Get the frame positions
        frame_pos1 = self.robot.cdata.oMf[frame_id1].translation
        frame_pos2 = self.robot.cdata.oMf[frame_id2].translation
        
        # Select the constrained axes
        active_frame_pos1 = frame_pos1[self.axes]
        active_frame_pos2 = frame_pos2[self.axes]

        # Calculate the difference (frame2 - frame1)
        diff_frame_pos = active_frame_pos2 - active_frame_pos1
        
        self.constraint = ca.Function(
            self.name + "_step_length_constraint", 
            [q], [diff_frame_pos],
            ["q"], ["diff_frame_pos"]
        )

    def constraint_function(self, x, S):
        """
        Calculates the relative position (difference) between the specified axes of the two frames.
        Returns frame2_position - frame1_position for the specified axes.
        """
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        return self.constraint(q) 