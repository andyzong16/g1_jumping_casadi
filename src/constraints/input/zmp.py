# zmp_constraint.py
from typing import Dict, List
import numpy as np
import casadi as ca

from src.constraints.base import InputConstraint
from src.robot import Robot

# TODO: Support multiple feet
class ZMPConstraint(InputConstraint):
    """
    Inequality constraint enforcing ZMP (Zero Moment Point) constraints
    to keep the ZMP within the foot support polygon.
    
    Based on the constraints:
    la*fz > mx    (ZMP_x > -la)
    mx > -lb*fz   (ZMP_x < lb)
    Lb*fz > my    (ZMP_y > -Lb)
    my > -La*fz   (ZMP_y < La)
    
    Where:
    - f = [fx, fy, fz, mx, my, mz] are the contact forces and moments
    - la, lb, La, Lb are foot dimensions
    - ZMP_x = mx/fz, ZMP_y = my/fz
    """

    def __init__(
        self,
        name: str,
        robot: Robot,
        index_key: Dict,
        parameters: Dict,  # must contain "contact_frames" & foot dimensions
        lb: np.array = None,
        ub: np.array = None,
    ):
        if "contact_frames" not in parameters:
            raise KeyError("`contact_frames` must be provided.")
        if "foot_dimensions" not in parameters:
            raise KeyError("`foot_dimensions` must be provided.")

        self.robot: Robot = robot
        self.contact_frames: List[str] = parameters["contact_frames"]
        
        # Extract foot dimensions
        foot_dims = parameters["foot_dimensions"]
        self.la = float(foot_dims.get("la", 0.1))  # front half-length
        self.lb = float(foot_dims.get("lb", 0.1))  # back half-length
        self.La = float(foot_dims.get("La", 0.05))  # left half-width
        self.Lb = float(foot_dims.get("Lb", 0.05))  # right half-width

        self.force_dof = index_key[self.contact_frames[0]][1] - index_key[self.contact_frames[0]][0]

        # Check that we have 6 DOF for forces (fx, fy, fz, mx, my, mz)
        if self.force_dof != 6 and self.force_dof != 5:
            raise ValueError("ZMP constraint requires 6 or 5 DOF forces (fx, fy, fz, mx, my, mz)")

        # --- bounds: g(u) >= 0  →  lb = 0, ub = +∞ ---------------------------
        # Four constraints per contact frame (la*fz > mx, mx > -lb*fz, Lb*fz > my, my > -La*fz)
        if self.force_dof == 6:
            n_per = 4
        elif self.force_dof == 5:
            n_per = 2
        else:
            raise ValueError("ZMP constraint requires 6 or 5 DOF forces (fx, fy, fz, mx, my, mz)")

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

        self._create_zmp_constraint(n_per)

    def constraint_function(self, u):
        """
        Signature matches the optimiser: evaluate(x_k, u, x_kp1, S)
        – we ignore the unused inputs and only look at `u`.
        """
        g_list = []
        for frame in self.contact_frames:
            idx = slice(*self.index_key[frame])  # force decision vars
            F = u[idx]  # [fx, fy, fz, mx, my, mz]

            g_list.append(self._zmp_fun(F))

        return ca.vertcat(*g_list)

    def _create_zmp_constraint(self, n_per: int):
        """
        Pre-builds a CasADi Function g(F) implementing the ZMP constraints
        so we don't rebuild symbolic graphs every time `evaluate` is called.
        """
        # F = [fx, fy, fz, mx, my, mz]
        # ZMP constraints:
        # la*fz > mx    (ZMP_x > -la)
        # mx > -lb*fz   (ZMP_x < lb)
        # Lb*fz > my    (ZMP_y > -Lb)
        # my > -La*fz   (ZMP_y < La)
        if self.force_dof == 6:
            Fsym = ca.SX.sym("F", 6)
            fx, fy, fz, mx, my, mz = Fsym[0], Fsym[1], Fsym[2], Fsym[3], Fsym[4], Fsym[5]
            gsym = ca.vertcat(
                self.la * fz - mx,      # la*fz > mx
                mx + self.lb * fz,      # mx > -lb*fz
                self.Lb * fz - my,      # Lb*fz > my
                my + self.La * fz       # my > -La*fz
            )
        elif self.force_dof == 5:
            Fsym = ca.SX.sym("F", 5)
            fx, fy, fz, mx, mz = Fsym[0], Fsym[1], Fsym[2], Fsym[3], Fsym[4]

      
            gsym = ca.vertcat(
                self.la * fz - mx,      # la*fz > mx
                mx + self.lb * fz,      # mx > -lb*fz
            )

        # cached callable: g(F) → ℝ⁴
        self._zmp_fun = ca.Function("zmp", [Fsym], [gsym], ["F"], ["g"])
            