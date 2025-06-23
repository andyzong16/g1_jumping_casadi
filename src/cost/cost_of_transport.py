from typing import Dict
import casadi as ca
import pinocchio as pin
import pinocchio.casadi as cpin

from src.robot import Robot
from src.cost.cost import Cost


class CostOfTransport(Cost):
    """Cost that penalizes the mechanical cost of transport."""

    def __init__(self, name: str, robot: Robot, movement_frame: str, local_movement_dir: str,
                 weight: float = 1.0, index_key: Dict = None, parameters: Dict = None):
        """Initialize the cost of transport."""
        super().__init__(name=name,
                         weight=weight,
                         index_key=index_key,
                         parameters=parameters)

        self.robot = robot
        self.movement_frame = movement_frame
        self.local_movement_dir = local_movement_dir

        self.create_cost()
    def create_cost(self):
        nq = self.robot.model.nq
        nv = self.robot.model.nv
        nu = self.robot.nj_act
        q = ca.SX.sym("q", nq)
        v = ca.SX.sym("v", nv)
        u = ca.SX.sym("u", nu)

        vabs = ca.fabs(v[self.robot.FLOATING_VEL:])
        uabs = ca.fabs(u[self.index_key["u"][0]:self.index_key["u"][1]])

        P = ca.dot(vabs, uabs)

        # Compute the frame velocity
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q, v)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        frame_idx = self.robot.get_frame_id(self.movement_frame)
        frame_vel = cpin.getFrameVelocity(self.robot.cmodel, self.robot.cdata, frame_idx, pin.LOCAL).linear

        g = 9.81

        if self.local_movement_dir == "x":
            movement_idx = 0
        elif self.local_movement_dir == "y":
            movement_idx = 1
        elif self.local_movement_dir == "z":
            movement_idx = 2
        else:
            raise ValueError("Local movement direction must be 'x', 'y', 'z'!")

        # Add small epsilon to prevent division by zero
        epsilon = 1e-6
        frame_vel_magnitude = ca.fabs(frame_vel[movement_idx]) + epsilon

        cost = (1/(self.robot.mass*frame_vel_magnitude*g)) * P
        # return (1/(self.robot.mass*frame_vel_magnitude*g)) * P
    
        self.cost = ca.Function(self.name + "_cost", [q, v, u], [cost],
                                      ["q", "v", "u"], ["cost"])

    

    def cost_function(self, x, u, S):
        """Compute the cost of transport."""

        # Sum the power at each joint
        # Note that we are using the positive and negative power as defined here: https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=7140004
        v = x[self.index_key["v"][0]:self.index_key["v"][1]]
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        u = x[self.index_key["u"][0]:self.index_key["u"][1]]

        return self.cost(q, v, u)