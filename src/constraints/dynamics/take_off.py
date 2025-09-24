from typing import Dict, List
import casadi as ca
import pinocchio as pin
import pinocchio.casadi as cpin
import numpy as np
from src.robot import Robot
from src.constraints.base import Constraint, ConstraintType
from src.utils.math import quat_from_euler_xyz, euler_xyz_from_quat


class TakeOff(Constraint):
    def __init__(self, name: str, robot: Robot, relaxation: float,
                 relabel_matrix: np.ndarray, index_key: Dict):
        if relaxation < 0:
            raise ValueError("Relaxation must be positive!")
        lb = -relaxation * np.ones(robot.nv + robot.nq)
        ub = relaxation * np.ones(robot.nv + robot.nq)

        super().__init__(name=name,
                         is_equality=False,  # True,
                         lb=lb,
                         ub=ub,
                         index_key=index_key)

        self.name = name
        # Relabel matrix (numpy or CasADi)
        self.R = relabel_matrix
        self.robot = robot
        self.index_key = index_key

        self.create_constraint()

    def _get_constraint_type(self) -> ConstraintType:
        """Return dynamics constraint type."""
        return ConstraintType.DYNAMICS

    def create_constraint(self):
        nq = self.robot.model.nq
        nv = self.robot.model.nv

        q = ca.SX.sym("q", nq)
        v = ca.SX.sym("v", nv)

        qn = ca.SX.sym("qn", nq)
        vn = ca.SX.sym("vn", nv)

        pos_err = q - qn
        vel_err = v - vn

        # pos_err *= 0
        # vel_err *= 0

        print(f"pos_err shape: {pos_err.shape}")
        print(f"vel_err shape: {vel_err.shape}")

        self.constraint = ca.Function("disc_map", [q, v, qn, vn], [pos_err, vel_err], ["q", "v", "qn", "vn"],
                                      ["q_err", "dq_err"])


    def constraint_function(self, x, xn):
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        v = x[self.index_key["v"][0]:self.index_key["v"][1]]

        qn = xn[self.index_key["q"][0]:self.index_key["q"][1]]
        vn = xn[self.index_key["v"][0]:self.index_key["v"][1]]

        q_err, dq_err = self.constraint(q, v, qn, vn)
        error = ca.vertcat(q_err, dq_err)
        return error

    def evaluate(self, Xk, Uk, Xkp1, Sk):
        return self.constraint_function(Xk, Xkp1)