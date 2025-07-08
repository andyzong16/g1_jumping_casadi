# friction_cone_constraint.py
from typing import Dict, List
import numpy as np
import casadi as ca

from src.constraints.base import InputConstraint, ConstraintType
from src.robot import Robot


class FrictionConeConstraint(InputConstraint):
    """
    Inequality constraint enforcing a Coulomb friction cone
    ‖(fx, fy)‖₁ ≤ μ √2 fz  with fz ≥ 0
    on each active contact frame.
    """

    def __init__(
        self,
        name: str,
        robot: Robot,
        index_key: Dict,              # same mapping you use elsewhere
        parameters: Dict,             # must contain "contact_frames" & "mu"
        lb: np.array = None,
        ub: np.array = None,
    ):
        if "contact_frames" not in parameters:
            raise KeyError("`contact_frames` must be provided.")
        if "mu" not in parameters:
            raise KeyError("Static friction coefficient `mu` must be provided.")

        self.robot: Robot = robot
        self.contact_frames: List[str] = parameters["contact_frames"]
        self.mu_val: float = float(parameters["mu"])
        self.gamma_val: float = float(parameters["gamma"])

        self.force_dof = index_key[self.contact_frames[0]][1] - index_key[self.contact_frames[0]][0]

        # --- bounds: g(x) >= 0  →  lb = 0, ub = +∞ ---------------------------
        # Three constraints per planar contact, five per 3-D point contact
        n_per = 5 if self.force_dof == 3 else 7
        if lb is None:
            lb = np.zeros(len(self.contact_frames) * n_per)
        if ub is None:
            ub = np.full_like(lb, np.inf)

        super().__init__(
            name=name,
            is_equality=False,
            lb=lb,
            ub=ub,
            index_key=index_key,
            parameters=parameters,
        )

        self._create_friction_cone_constraint(n_per)

    # --------------------------------------------------------------------- #
    #  public evaluation:  g(u)  (x_k etc. are unused for this constraint)
    # --------------------------------------------------------------------- #
    def constraint_function(self, u):
        """
        Signature matches the optimiser: evaluate(x_k, u, x_kp1, S)
        – we ignore the unused inputs and only look at `u`.
        """
     
        g_list = []
        for frame in self.contact_frames:
            idx = slice(*self.index_key[frame])          # force decision vars
            F = u[idx]                                   # [fx, fy, fz] or [fx, fz] (planar)

            g_list.append(self._cone_fun(F))

        return ca.vertcat(*g_list)

    # --------------------------------------------------------------------- #
    #  helpers
    # --------------------------------------------------------------------- #
    def _create_friction_cone_constraint(self, n_per: int):
        """
        Pre-builds a CasADi Function  g(F)  implementing the friction cone
        so we don't rebuild symbolic graphs every time `evaluate` is called.
        """
        if self.robot.planar:
            raise NotImplementedError
            # F = [fx, fz]  (in the robot's local X–Z plane)
            Fsym = ca.SX.sym("F", 2)
            fx, fz = Fsym[0], Fsym[1]
            mu = self.mu_val
            gsym = ca.vertcat(
                fz,
                fx + (mu / ca.sqrt(2)) * fz,
                -fx + (mu / ca.sqrt(2)) * fz,
            )
        else:
            if self.force_dof == 3:
                # F = [fx, fy, fz]
                Fsym = ca.SX.sym("F", 3)
            elif self.force_dof == 6:
                Fsym = ca.SX.sym("F", 6)
            elif self.force_dof == 5:
                Fsym = ca.SX.sym("F", 5)
            else:
                raise NotImplementedError
            fx, fy, fz = Fsym[0], Fsym[1], Fsym[2]
            mu = self.mu_val
            gamma = self.gamma_val
            gsym = ca.vertcat(
                fz,
                fx + (mu / ca.sqrt(2)) * fz,
                -fx + (mu / ca.sqrt(2)) * fz,
                fy + (mu / ca.sqrt(2)) * fz,
                -fy + (mu / ca.sqrt(2)) * fz,
            )
            if self.force_dof == 6:
                # Add the torsional friction
                gsym = ca.vertcat(gsym,
                                  Fsym[5] + (gamma * fz),
                                  -Fsym[5] + (gamma * fz))
            elif self.force_dof == 5:
                gsym = ca.vertcat(gsym,
                                  Fsym[4] + (gamma * fz),
                                  -Fsym[4] + (gamma * fz))

        # cached callable:  g(F) → ℝⁿ   (n = 3 or 5)
        self._cone_fun = ca.Function("cone", [Fsym], [gsym], ["F"], ["g"])
