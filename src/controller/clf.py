"""
clf_qp_controller.py
Minimal Control-Lyapunov-Function QP for HZD/virtual-constraint walking
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import casadi as ca
import pinocchio as pin
import pinocchio.casadi as cpin


@dataclass
class CLFQPParams:
    kp: np.ndarray = None          # proportional gain for desired dyn
    kd: np.ndarray = None          # derivative gain for desired dyn
    alpha: float = 20.0            # CLF decay rate  (dotV <= -alpha V)
    u_min: Sequence[float] = None
    u_max: Sequence[float] = None
    
    def __post_init__(self):
        if self.kp is None:
            self.kp = np.array([100.0])
        if self.kd is None:
            self.kd = np.array([20.0])


class CLFQPController:
    """
    Builds V(z) = zᵀ P z from linear error dynamics and solves
        min_u ||u - u_ff||²
        s.t.  dot V <= -c V
              u_min ≤ u ≤ u_max
    """

    def __init__(
        self,
        model: pin.Model,
        virtual_constraint_fun,
        phase_variable_fun,
        params: CLFQPParams = CLFQPParams(),
    ):
        """
        virtual_constraint_fun: (q, τ) -> y  (Rⁿ × R → Rᵖ)
        phase_variable_fun    : (q)    -> τ  (Rⁿ → R)   monotonic in step
        """
        self.params = params
        self.model = cpin.Model(model)
        
        self.data = self.model.createData()
        self.vc_fun = virtual_constraint_fun
        self.phase_fun = phase_variable_fun

        self.nv = model.nv
        self.nj_act = model.nv - 6  # number of actuated joints (excluding base)
        self.np = self.nj_act   # output dimension matches actuated joints

        # ----------------------------------------------------------------------
        # Pre-compute Lyapunov matrix P from desired linear error dynamics
        A = np.block(
            [[np.zeros((params.kp.shape[0], params.kp.shape[0])), np.eye(params.kp.shape[0])],
             [-np.diag(params.kp), -np.diag(params.kd)]]
        )
        Q = np.eye(A.shape[0])

        
        # solve Aᵀ P + P A = -Q
        from scipy.linalg import solve_continuous_lyapunov
        self.P = solve_continuous_lyapunov(A.T, -Q)
        # ----------------------------------------------------------------------

        # Build CasADi symbols *once* (faster at run-time)
        self._build_casadi_controller()

    # --------------------------------------------------------------------------
    # Public interface
    # --------------------------------------------------------------------------

    def compute_control(self, q, dq):
        p_val = np.concatenate([q, dq])
        u0 = np.zeros((self.nj_act, 1))

        sol = self.qp_solver(
            x0=u0,
            p=p_val,
            lbx=self.params.u_min,
            ubx=self.params.u_max,
            lbg=-np.inf,
            ubg=0.0
        )
        return np.array(sol["x"]).squeeze()




    # --------------------------------------------------------------------------
    # Internal helpers
    # --------------------------------------------------------------------------

    def _build_casadi_controller(self):
        """Generate symbolic CLF-QP and wrap in a callable CasADi function."""

        nv = self.model.nv
        nq = self.model.nq
        nj_act = nq-7
        # ----- symbols ---------------------------------------------------------
        q_sym = ca.SX.sym("q", nq)
        dq_sym = ca.SX.sym("dq", nv)
        u_sym = ca.SX.sym("u", nj_act)

 
        # phase & output --------------------------------------------------------
        tau = self.phase_fun(q_sym)                  # scalar phase variable
        y   = self.vc_fun(q_sym[7:], tau)               # ℝᵖ outputs
        
        # Compute Jacobian with respect to full state
        dy = self.vc_fun.jacobian(q_sym) @ dq_sym
        

        z = ca.vertcat(y, dy)                       # error state

        # CLF -------------------------------------------------------------------
        V   = ca.mtimes([z.T, self.P, z])           # zᵀ P z
        dVdq = ca.gradient(V, q_sym)
        dVddq = ca.gradient(V, dq_sym)


        # ----- dynamics --------------------------------------------------------
        # USER-SUPPLIED call: replace with your own inverse dynamics wrapper.
        # ----------------------------------------------------------------------
        #   pin.computeABCD returns   M(q), h(q,dq), S (actuator map)
        # ----------------------------------------------------------------------
        # Use correct Pinocchio functions
        Minv = cpin.computeMinverse(self.model, self.data, q_sym)
        h = cpin.computeCoriolisMatrix(self.model, self.data, q_sym, dq_sym) @ dq_sym
        h += cpin.computeGeneralizedGravity(self.model, self.data, q_sym)

        # affine dynamics  ddq = M⁻¹ (u - h)

        # f = ca.vertcat(dq_sym, Minv @ (-h))          # drift
        # g = ca.vertcat(ca.SX.zeros((nv, nv)), Minv)  # act map

        LfV = ca.dot(dVdq[7:], dq_sym[6:]) + ca.dot(dVddq, Minv @ (-h))
        LgV = ca.mtimes([dVddq.T, Minv])               # row vector × matrix

        # ----- QP cost ---------------------------------------------------------
        u_ff = ca.SX.zeros((nj_act, 1))               # feed-forward, use 0 or precomp.
        #need a selection matrix here?
        #like 0 for floating based and 1 for actuated joints
        B = ca.SX.zeros((nv, nj_act))
        B[6:,:] = ca.SX.eye(nj_act)
        obj = ca.sumsqr(u_sym - u_ff)

        # QP constraint:  LfV + LgV u + alpha V <= 0
        clf_con = LfV + ca.mtimes(LgV, B @ u_sym) + self.params.alpha * V




        p = ca.vertcat(q_sym, dq_sym)
        nlp = {
            "x": u_sym,
            "p": p,           # <- parameter vector!
            "f": obj,
            "g": clf_con
        }
        opts = {
            "verbose": False,       # optional
            "print_time": False     # optional
        }
        self.qp_solver = ca.qpsol("solver", "qpoases", nlp, opts)

        



