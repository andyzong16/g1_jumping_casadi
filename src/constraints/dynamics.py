from typing import Dict
import numpy as np
# from src import Constraint, ConstraintType, Robot
from src.robot import Robot
from src.constraints.constraints import Constraint, ConstraintType

class DynamicsConstraint(Constraint):
    """Dynamics constraint class with signature (x_k, u, x_k+1, S)."""

    def __init__(self, name: str, robot: Robot,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize dynamics constraint."""
        super().__init__(name=name,
                         is_equality=True,
                         lb=0,
                         ub=0,
                         index_key=index_key,
                         parameters=parameters)

        self.robot = robot

        self.robot.create_dynamics()

        if "T" in self.parameters:
            print("`T` specified in the dynamics parameters. Using a fixed total domain time in the constraint.")
            self.fixed_time = True
        else:
            print("No `T` specified in the dynamics parameters. Using a variable (decision) domain time in the constraint.")
            self.fixed_time = False

        if "nodes" not in self.parameters:
            raise KeyError("`nodes` MUST be specified in the parameters dict for the dynamics constraint!")

    def _get_constraint_type(self) -> ConstraintType:
        """Return dynamics constraint type."""
        return ConstraintType.DYNAMICS

    def constraint_function(self, x_k, u, x_kp1, S):
        """Constraint function for dynamics constraint.
            The first value of S contains the total time for the domain.
        """
        if self.fixed_time:
            dt = self.parameters["T"]/self.parameters["nodes"]
        else:
            dt = S[self.index_key["T"][0]:self.index_key["T"][1]]/self.parameters["nodes"]

        q_k = x_k[self.index_key["q"][0]:self.index_key["q"][1]]
        v_k = x_k[self.index_key["v"][0]:self.index_key["v"][1]]
        x_kp1_constraint = self.robot.discrete_dynamics(q_k, v_k, u, dt)

        return x_kp1 - x_kp1_constraint

    def evaluate(self, x_k, u, x_k_plus_1, S):
        """Evaluate dynamics constraint: function(x_k, u, x_k+1, S)."""
        return self.constraint_function(x_k, u, x_k_plus_1, S)