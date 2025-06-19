from typing import Dict, List, Optional
import casadi as ca
import pinocchio as pin
import numpy as np
from src.robot import Robot

class DiscreteMap:
    def __init__(self,  name: str, robot: Robot, frame: str, relabel_matrix: np.ndarray, index_key: Dict):
        self.name = name
        self.R = relabel_matrix  # Relabel matrix (numpy or CasADi)
        self.robot = robot
        self.frame = frame
        self.index_key = index_key
    

    def position_reset_map(self, x, xn):
        return ca.mtimes(self.R, x) - xn
     
    def velocity_reset_map(self, q, dq_minus):
          """
          Plastic impact velocity reset.
          Parameters
          ----------
          q         : (nv,)  pre-impact generalized coordinates
          dq_minus  : (nv,)  pre-impact generalized velocities
          Returns
          -------
          dq_plus   : (nv,)  post-impact generalized velocities
          Delta     : (nv,nv) reset (projection) matrix  s.t. dq_plus = Delta @ dq_minus
          """

          # --- 1. Inertia matrix ---------------------------------------------------
          # pin.computeMassMatrix returns an np.ndarray; convert to CasADi DM
          D_inv = ca.DM(pin.computeMinverse(self.robot.model, self.robot.data, q))

          # --- 2. Contact Jacobian -------------------------------------------------
          # Stack the translational part (rows 0:3) of each active contact frame
          Jc_rows = []
          for frame_name in self.contact_frames:          # self.contact_frames is a list of strings
               fid  = self.robot.model.getFrameId(frame_name)
               J6   = pin.computeFrameJacobian(self.robot.model, self.robot.data, q, fid, pin.LOCAL)
               Jc_rows.append(J6[:3, :])                  # keep x-y-z, discard angular rows
          Jc = ca.DM(np.vstack(Jc_rows))                 # (nc, nv)

          # --- 3. Build the reset matrix Δ ----------------------------------------
          # A = Jc D⁻¹ Jcᵀ  (nc×nc);  assume it is nonsingular
          A     = Jc @ D_inv @ Jc.T
          A_inv = ca.inv(A)                              # or ca.pinv for robustness
          Delta = ca.eye(self.robot.model.nv) - D_inv @ Jc.T @ A_inv @ Jc

          # --- 4. Apply Δ to get post-impact velocity -----------------------------
          dq_plus = Delta @ dq_minus

          return dq_plus, Delta
    
    def impact_reset_map(self, q, dq):

               # R(q⁻) → q⁺
          q_post = ca.mtimes(self.R, q)  # assuming self.R is a casadi.MX/DM matrix

          # --- 2. Velocity reset -------------------------------------------------
          dq_post, Delta = self.velocity_reset_map(q, dq)

          # --- 3. Chain rule: dq⁺ = ∂R/∂q ⋅ Δ ⋅ dq⁻ ------------------------------
          # ∂R/∂q is a Jacobian matrix of the reset map at q⁻
          dR_dq = ca.jacobian(ca.mtimes(self.R, q), q)  # or use ca.jacobian(self.R_func(x), x) if R is nonlinear

          dq_post = ca.mtimes(dR_dq, ca.mtimes(Delta, dq))  # final post-impact velocity

          return q_post, dq_post


    def constraint_function(self, x, xn):
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        v = x[self.index_key["v"][0]:self.index_key["v"][1]]

        qn = xn[self.index_key["q"][0]:self.index_key["q"][1]]
        vn = xn[self.index_key["v"][0]:self.index_key["v"][1]]

        q_post, dq_post = self.impact_reset_map(q, v)

        return q_post-qn, dq_post-vn

