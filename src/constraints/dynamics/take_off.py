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

    # def velocity_reset_map(self, q):
    #     """Plastic impact velocity reset."""
    #
    #     # --- 1. Inertia matrix ---------------------------------------------------
    #     # pin.computeMassMatrix returns an np.ndarray; convert to CasADi DM
    #     cpin.computeMinverse(self.robot.cmodel, self.robot.cdata, q)
    #     D_inv = self.robot.cdata.Minv
    #
    #     # --- 2. Contact Jacobian -------------------------------------------------
    #     # Stack the translational part (rows 0:3) of each active contact frame
    #     Jc_rows = []
    #     cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q)
    #     cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)
    #
    #     # self.contact_frames is a list of strings
    #     Jc_rows = []
    #
    #     for i, frame_name in enumerate(self.contact_frames):
    #         fid = self.robot.model.getFrameId(frame_name)
    #         J6 = cpin.computeFrameJacobian(self.robot.cmodel, self.robot.cdata, q, fid, pin.LOCAL)
    #         Jc_rows.append(J6)
    #
    #     Jc = ca.vertcat(*Jc_rows)  # shape: (6, nv)
    #
    #     # --- 3. Build the reset matrix Δ ----------------------------------------
    #     # A = Jc D⁻¹ Jcᵀ  (nc×nc);  assume it is nonsingular
    #     A = Jc @ D_inv @ Jc.T
    #     A_inv = ca.inv(A)  # or ca.pinv for robustness
    #     Delta = ca.SX.eye(self.robot.model.nv) - D_inv @ Jc.T @ A_inv @ Jc
    #
    #     return Delta
    #
    # def create_constraint(self):
    #     nq = self.robot.model.nq
    #     nv = self.robot.model.nv
    #
    #     q = ca.SX.sym("q", nq)
    #     v = ca.SX.sym("v", nv)
    #
    #     qn = ca.SX.sym("qn", nq)
    #     vn = ca.SX.sym("vn", nv)
    #
    #     q_post, dq_post = self.impact_reset_map(q, v)
    #
    #     qn_rpy = ca.vertcat(euler_xyz_from_quat(qn[3:7]), qn[-self.robot.nj_act:])
    #
    #     pos_err = q_post[3:] - qn_rpy
    #     vel_err = (dq_post - vn)
    #
    #     vel_err[2] *= 0.0
    #
    #     self.constraint = ca.Function("disc_map", [q, v, qn, vn], [pos_err, vel_err], ["q", "v", "qn", "vn"],
    #                                   ["q_err", "dq_err"])
    #
    # def impact_reset_map(self, q, dq):
    #     # R(q⁻) → q⁺
    #
    #     # Relabel the base orientation
    #     rpy = euler_xyz_from_quat(q[3:7], False)
    #
    #     # Output the orientation in rpy
    #     qrpy = ca.vertcat(q[0:3], rpy, q[-self.robot.nj_act:])
    #
    #     q_post = self.R @ qrpy
    #
    #     # --- 2. Velocity reset -------------------------------------------------
    #     Delta_q = self.velocity_reset_map(q)
    #
    #     # --- 3. Chain rule: dq⁺ = ∂R/∂q ⋅ Δ ⋅ dq⁻ ------------------------------
    #     dq_post = self.R @ Delta_q @ dq
    #
    #     return q_post, dq_post
    #
    # def constraint_function(self, x, xn):
    #     q = x[self.index_key["q"][0]:self.index_key["q"][1]]
    #     v = x[self.index_key["v"][0]:self.index_key["v"][1]]
    #
    #     qn = xn[self.index_key["q"][0]:self.index_key["q"][1]]
    #     vn = xn[self.index_key["v"][0]:self.index_key["v"][1]]
    #
    #     q_err, dq_err = self.constraint(q, v, qn, vn)
    #     error = ca.vertcat(q_err, dq_err)
    #     return error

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