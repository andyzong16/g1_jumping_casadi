from typing import Dict

import casadi as ca
import pinocchio.casadi as cpin
import pinocchio as pin
from src.constraints.base import Constraint, StateConstraint
from src.robot import Robot
import numpy as np

from src.constraints.state.frame_orientation import matrix_to_rpy_symbolic

class HolonomicConstraint(StateConstraint):
    """
    Holonomic constraint for maintaining a frame at a desired position and orientation.
    
    Enforces that the specified frame maintains:
    - Desired position (x, y, z)
    - Desired orientation on specified axes (roll, pitch, yaw)
    - Zero linear velocity
    - Zero angular velocity on specified axes
    
    The orientation constraint can be applied to specific axes only (e.g., just yaw)
    by specifying the 'axes' parameter.
    """

    def __init__(self, name: str, robot: Robot, frame: str, relaxation: float, index_key: Dict, desired_pos: np.ndarray, desired_ori: np.ndarray, axes: list = None):
        """
        Initialize the holonomic constraint.
        
        Args:
            name: Name of the constraint
            robot: Robot model
            frame: Frame to constrain
            relaxation: Relaxation parameter for inequality constraint
            index_key: Variable index mapping
            desired_pos: Desired position [x, y, z]
            desired_ori: Desired orientation values for the specified axes
            axes: List of orientation axes to constrain [0=roll, 1=pitch, 2=yaw]. 
                  Defaults to [0, 1, 2] (all axes). Length of desired_ori must match length of axes.
        """
        if relaxation < 0:
            raise ValueError("Relaxation must be positive!")

        # Handle axes selection for orientation constraints
        self.axes = axes if axes is not None else [0, 1, 2]  # Default to all three axes (roll, pitch, yaw)
        
        # Validate axes
        if not all(axis in [0, 1, 2] for axis in self.axes):
            raise ValueError("Orientation axes must be 0 (roll), 1 (pitch), or 2 (yaw)")
        
        # Validate desired_ori length matches number of constrained axes
        if len(desired_ori) != len(self.axes):
            raise ValueError(f"Length of desired_ori ({len(desired_ori)}) must match number of constrained axes ({len(self.axes)})")
        
        # Calculate constraint size: 3 pos + 3 vel + len(axes) ori + len(axes) ori_vel
        constraint_size = 6 + 2 * len(self.axes)
        
        lb = -relaxation*np.ones(constraint_size)
        ub = relaxation*np.ones(constraint_size)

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
        
        # Select only the constrained axes for orientation error
        frame_euler_constrained = ca.vertcat(*[frame_euler[axis] for axis in self.axes])
        desired_ori_constrained = ca.vertcat(*[self.desired_ori[i] for i in range(len(self.desired_ori))])
        
        foot_ori_err = frame_euler_constrained - desired_ori_constrained
        foot_vel_err = frame_vel.linear 
        
        # Select only the constrained axes for angular velocity error
        frame_angular_vel = frame_vel.angular
        foot_ori_vel_err = ca.vertcat(*[frame_angular_vel[axis] for axis in self.axes])
        err = ca.vertcat(foot_pos_err, foot_vel_err, foot_ori_err, foot_ori_vel_err)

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
