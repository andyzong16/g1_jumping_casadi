from typing import Dict, List
import casadi as ca
import pinocchio as pin
import pinocchio.casadi as cpin
import numpy as np
from src.robot import Robot
from src.constraints.base import Constraint, ConstraintType

class DiscreteMap(Constraint):
    def __init__(self, name: str, robot: Robot, frame: str, relaxation: float,
                 relabel_matrix: np.ndarray, index_key: Dict, 
                 contact_frames: List[str] = None):
        if relaxation < 0:
            raise ValueError("Relaxation must be positive!")
        lb = -relaxation*np.ones(2*robot.nj_act)
        ub = relaxation*np.ones(2*robot.nj_act)

        super().__init__(name=name,
                         is_equality=False, #True,
                         lb=lb,
                         ub=ub,
                         index_key=index_key)
        
        self.name = name
        # Relabel matrix (numpy or CasADi)
        self.R = relabel_matrix
        self.Rv = relabel_matrix[1:,1:]
        self.robot = robot
        self.frame = frame
        self.index_key = index_key
        # Use provided contact_frames or default to the single frame
        if contact_frames is not None:
            self.contact_frames = contact_frames
        else:
            self.contact_frames = [frame]

        self.create_constraint()

    def _get_constraint_type(self) -> ConstraintType:
        """Return dynamics constraint type."""
        return ConstraintType.DYNAMICS
    
     
    def velocity_reset_map(self, q, dq_minus):
        """
        Plastic impact velocity reset.
        Parameters
        ----------
        q         : (nq,)  pre-impact generalized coordinates
        dq_minus  : (nv,)  pre-impact generalized velocities
        Returns
        -------
        dq_plus   : (nv,)  post-impact generalized velocities
        Delta     : (nq,nq) reset (projection) matrix  s.t. q_plus = Delta @ q_minus
        """

        # --- 1. Inertia matrix ---------------------------------------------------
        # pin.computeMassMatrix returns an np.ndarray; convert to CasADi DM
        cpin.computeMinverse(self.robot.cmodel, self.robot.cdata, q)
        D_inv = self.robot.cdata.Minv

        # --- 2. Contact Jacobian -------------------------------------------------
        # Stack the translational part (rows 0:3) of each active contact frame
        Jc_rows = []
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        # self.contact_frames is a list of strings
        Jc_rows = []

        for i, frame_name in enumerate(self.contact_frames):
            fid = self.robot.model.getFrameId(frame_name)
            J6 = cpin.computeFrameJacobian(self.robot.cmodel, self.robot.cdata, q, fid, pin.LOCAL)
            Jlin = J6[:3, :]  # take linear part

            if i == 0:  # toe → keep x, y, z
                Jc_rows.append(Jlin[0, :])  # x
                Jc_rows.append(Jlin[1, :])  # y
                Jc_rows.append(Jlin[2, :])  # z
            # elif i == 1:  # heel → keep x, z only
            #     Jc_rows.append(Jlin[0, :])  # x
            #     Jc_rows.append(Jlin[2, :])  # z

        Jc = ca.vertcat(*Jc_rows)  # shape: (5, nv)


        # --- 3. Build the reset matrix Δ ----------------------------------------
        # A = Jc D⁻¹ Jcᵀ  (nc×nc);  assume it is nonsingular
        A = Jc @ D_inv @ Jc.T
        A_inv = ca.inv(A)  # or ca.pinv for robustness
        Delta = ca.SX.eye(self.robot.model.nv) - D_inv @ Jc.T @ A_inv @ Jc

        return Delta
    
    def create_constraint(self):
        nq = self.robot.model.nq
        nv = self.robot.model.nv
        
        q = ca.SX.sym("q", nq)
        v = ca.SX.sym("v", nv)

        q_post, dq_post = self.impact_reset_map(q, v)

        self.discrete_map = ca.Function("disc_map", [q, v], [q_post, dq_post], ["q", "v"], ["q_post", "dq_post"])

    def impact_reset_map(self, q, dq):
        # R(q⁻) → q⁺        
        q_post = self.R @ q

        # --- 2. Velocity reset -------------------------------------------------
        Delta_q = self.velocity_reset_map(q, dq)

        # --- 3. Chain rule: dq⁺ = ∂R/∂q ⋅ Δ ⋅ dq⁻ ------------------------------
        dq_post = self.Rv @ Delta_q @ dq

        return q_post, dq_post

    def constraint_function(self, x, xn):
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        v = x[self.index_key["v"][0]:self.index_key["v"][1]]

        qn = xn[self.index_key["q"][0]:self.index_key["q"][1]]
        vn = xn[self.index_key["v"][0]:self.index_key["v"][1]]

        # TODO: Debug velocity reset
        q_post, dq_post = self.discrete_map(q, v)
        pos_err = (q_post - qn)[-self.robot.nj_act:]
        vel_err = (dq_post- vn)[-self.robot.nj_act:]
        # pos_err = (self.R @ q - qn)[-self.robot.nj_act:]
        # vel_err = 0.0*(self.Rv @ v - vn)[-self.robot.nj_act:]
        # error = ca.vertcat(q_post-qn, dq_post-vn)
        error = ca.vertcat(pos_err, vel_err)
        return error


    def evaluate(self, Xk, Uk, Xkp1, Sk):
        return self.constraint_function(Xk, Xkp1)