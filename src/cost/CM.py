from typing import Dict
import casadi as ca
import pinocchio.casadi as cpin

from src.robot import Robot
from src.cost.cost import Cost


class CentroidalMomentum(Cost):
    """Cost that penalizes the mechanical cost of transport."""

    def __init__(self, name: str, robot: Robot, weight: float = 1.0,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize the cost of transport."""
        super().__init__(name=name,
                         weight=weight,
                         index_key=index_key,
                         parameters=parameters)

        self.robot = robot

        self.create_cost()

    def create_cost(self):
        nq = self.robot.model.nq
        nv = self.robot.model.nv
        q = ca.SX.sym("q", nq)
        v = ca.SX.sym("v", nv)

        h = cpin.computeCentroidalMomentum(
            self.robot.cmodel, self.robot.cdata, q, v)
        L = h.angular
        cost = ca.dot(L, L)

        self.cost = ca.Function(
            self.name + "_cost", [q, v], [cost],
            ["q", "v"], ["cost"])

    def cost_function(self, x, u, S):
        """Compute the cost of transport."""

        v = x[self.index_key["v"][0]:self.index_key["v"][1]]
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]

        return self.cost(q, v)