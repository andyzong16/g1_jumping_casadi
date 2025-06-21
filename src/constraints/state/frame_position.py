from typing import Dict, List
import numpy as np
import casadi as ca
import pinocchio as pin
import pinocchio.casadi as cpin
from src.constraints.base import StateConstraint
from src.robot import Robot


class FramePositionConstraint(StateConstraint):
    """
    Constrains the position of a specific frame in the robot model.
    Allows specifying which axes (x, y, z) to constrain.
    """

    def __init__(self, name: str, robot: Robot, frame: str, index_key: Dict,
                 lb: np.ndarray = None, ub: np.ndarray = None,
                 axes: List[int] = None):
        """
        Args:
            name: Name of the constraint.
            robot: The robot model.
            frame: The name of the frame to constrain.
            index_key: Dictionary mapping variable names to their indices.
            lb: Lower bound for the constrained axes.
            ub: Upper bound for the constrained axes.
            axes: A list of indices (0 for x, 1 for y, 2 for z) to constrain.
                  If None, all axes are constrained.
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

        # Get the frame velocity
        # cpin.frameforwardkinematics(self.robot.cmodel, self.robot.cdata, q, v)
        frame_pos = self.robot.cdata.oMf[frame_id].translation
        
        active_frame_pos = frame_pos[self.axes]
        
        self.constraint = ca.Function(
            self.name + "_position_constraint", 
            [q], [active_frame_pos],
            ["q"], ["active_frame_pos"]
        )

    def constraint_function(self, x, S):
        """
        Calculates the position of the specified axes of the frame.
        """
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        return self.constraint(q) 