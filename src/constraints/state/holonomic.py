from typing import Dict

import casadi as ca
import pinocchio.casadi as cpin
import pinocchio as pin
from src.constraints.base import Constraint, StateConstraint
from src.robot import Robot
import numpy as np

from src.constraints.state.frame_orientation import matrix_to_rpy_symbolic

class HolonomicConstraint(StateConstraint):
    """Holonomic constraint."""

    def __init__(self, name: str, robot: Robot, frame: str, relaxation: float, index_key: Dict, desired_pos: np.ndarray, desired_ori: np.ndarray):
        """Initialize the holonomic constraint."""
        if relaxation < 0:
            raise ValueError("Relaxation must be positive!")

        lb = -relaxation*np.ones(12)
        ub = relaxation*np.ones(12)

        super().__init__(name=name,
                         is_equality=False, #True,
                         lb=lb,
                         ub=ub,
                         index_key=index_key)

        self.frame = frame
        self.robot = robot
        self.desired_pos = desired_pos
        self.desired_ori = desired_ori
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
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q, v)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        # Get the frame velocity
        # cpin.frameforwardkinematics(self.robot.cmodel, self.robot.cdata, q, v)
        frame_pos = self.robot.cdata.oMf[frame_id].translation
        frame_ori = self.robot.cdata.oMf[frame_id].rotation
        
        frame_vel = cpin.getFrameVelocity(self.robot.cmodel, self.robot.cdata, frame_id, pin.LOCAL)

        foot_pos_err = (frame_pos - self.desired_pos)


        frame_euler = matrix_to_rpy_symbolic(frame_ori)
        if len(self.desired_ori) == 2:
            foot_ori_err = frame_euler - [self.desired_ori[0], 0.0, self.desired_ori[1]]
        else:
            foot_ori_err = frame_euler - self.desired_ori
        foot_vel_err = frame_vel.linear 
        foot_ori_vel_err = frame_vel.angular 

        if len(self.desired_ori) == 2:
            foot_ori_err[1] *= 0.0
            foot_ori_vel_err[1] *= 0.0
        err = ca.vertcat(foot_pos_err, foot_vel_err, foot_ori_err, foot_ori_vel_err)
        # err = frame_pos 
        # - self.desired_pos
        # import pdb; pdb.set_trace()
        # Setup the constraint

        if self.robot.planar:
            err[1] *= 0.0
            err[4] *= 0.0

        self.constraint = ca.Function(self.name + "_holonomic_constraint", [q, v], [err],
                                      ["q", "v"], ["err"])

    def constraint_function(self, x, S):
        """Call the constraint function."""
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        v = x[self.index_key["v"][0]:self.index_key["v"][1]]
        return self.constraint(q, v)
