from typing import Dict, List

import casadi as ca
import pinocchio.casadi as cpin
import pinocchio as pin
from src.constraints.base import StateConstraint
from src.robot import Robot
import numpy as np


class FrameRateConstraint(StateConstraint):
    """
    Constrains the rate of change of a specific frame in the robot model.
    Allows specifying which axes (roll, pitch, yaw) to constrain.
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
        self.axes = axes if axes is not None else [0, 1, 2,3,4,5]

        super().__init__(name=name, is_equality=False, lb=lb, ub=ub, index_key=index_key)
        
        if lb is not None and len(self.axes) != len(self.lower_bound):
             raise ValueError("The length of the lower bound must match the number of constrained axes.")
        if ub is not None and len(self.axes) != len(self.upper_bound):
            raise ValueError("The length of the upper bound must match the number of constrained axes.")

        self._build_casadi_function()

    def _build_casadi_function(self):
        """Pre-builds a CasADi function to improve performance."""
        nq = self.robot.model.nq
        nv = self.robot.model.nv
        q = ca.SX.sym("q", nq)
        v = ca.SX.sym("v", nv)
        frame_id = self.robot.get_frame_id(self.frame)

        # Update the forward kinematics
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q,v)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        frame_vel = cpin.getFrameVelocity(self.robot.cmodel, self.robot.cdata, frame_id, pin.LOCAL_WORLD_ALIGNED)   # TODO: Should this be local world aligned?
        frame_vel_constraint = ca.vertcat(frame_vel.linear, frame_vel.angular)

        # Select the constrained axes
        active_frame_vel = frame_vel_constraint[self.axes]
        
        self.constraint = ca.Function(
            self.name, [q,v], [active_frame_vel],
            ['q', 'v'], ['active_frame_vel']
        )

    def constraint_function(self, x, S):
        """
        Calculates the orientation of the specified axes of the frame.
        Always returns direct orientation values (roll, pitch, yaw in radians).
        """
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        v = x[self.index_key["v"][0]:self.index_key["v"][1]]
        return self.constraint(q,v)
