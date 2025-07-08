import casadi as ca
import numpy as np
import pinocchio.casadi as cpin
from typing import Dict, List
from src.constraints.base import StateConstraint
from src.robot import Robot


class SigmoidStairConstraint(StateConstraint):
    """Smooth stair constraint using a two-step sigmoid approximation."""
    
    def __init__(self, name: str, robot: Robot, frame: str,
                 step_x: List[float], step_height: float,
                 steepness: float = 1000.0, safety_margin: float = 0.05,
                 index_key: Dict = None):
        """
        Args:
            name: Constraint name.
            robot: Robot model.
            frame: Frame to apply constraint on (e.g., "left_toe").
            step_x: [x1, x2] positions of step transitions.
            step_height: Height of each step (same for both).
            steepness: Steepness factor of the sigmoid (default 1000).
            safety_margin: Extra clearance above stair.
            index_key: Index dictionary for state slicing.
        """
        self.robot = robot
        self.frame = frame
        self.step_x = step_x.squeeze()
        self.step_height = step_height
        self.steepness = steepness
        self.safety_margin = safety_margin

        super().__init__(name=name,
                         is_equality=False,
                         lb=np.array([0.0]),  # Enforce z ≥ required height
                         ub=np.array([np.inf]),
                         index_key=index_key)

        self.constraint = None
        self.create_constraint()

    def _sigmoid_steps(self, x):
        """Returns a smooth step approximation of stair height."""
        c = self.steepness
        x1, x2 = self.step_x

        step1 = 1 / (1 + ca.exp(-c * (x - x1)))
        step2 = 1 / (1 + ca.exp(-c * (x - x2)))

        # Total height: step1 + step2 - 1 ∈ [0, 1, 2] × step_height
        return (step1 + step2 - 1) * self.step_height

    def create_constraint(self):
        nq = self.robot.model.nq
        q = ca.SX.sym("q", nq)

        frame_id = self.robot.get_frame_id(self.frame)

        # Forward kinematics
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        pos = self.robot.cdata.oMf[frame_id].translation

        # Sigmoid stair function evaluated at x-position
        stair_z = self._sigmoid_steps(pos[0])

        # Constraint: foot_z ≥ stair_z + safety_margin
        constraint_expr = pos[2] - (stair_z + self.safety_margin)

        self.constraint = ca.Function(
            f"{self.name}_sigmoid_stair_constraint",
            [q], [constraint_expr],
            ["q"], ["constraint"]
        )

    def constraint_function(self, x, S):
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        return self.constraint(q)
