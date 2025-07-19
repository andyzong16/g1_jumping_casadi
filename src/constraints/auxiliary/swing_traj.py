from typing import Dict

import casadi as ca
import pinocchio.casadi as cpin
from src.constraints.base import AuxiliaryConstraint
from src.robot import Robot
import numpy as np


class SwingTrajectoryConstraint(AuxiliaryConstraint):
    """Swing trajectory constraint for foot clearance and step size."""

    def __init__(self, name: str, robot: Robot, frame: str, 
                 index_key: Dict, parameters: Dict, lb: np.ndarray = None, 
                 ub: np.ndarray = None):
        """Initialize the swing trajectory constraint.
        
        Args:
            name: Constraint name
            robot: Robot object
            frame: Frame name (e.g., "left_toe", "right_toe")
            index_key: State indexing dictionary
            parameters: Dictionary of parameters containing:
                - num_nodes: Number of nodes in the trajectory
                - min_clearance: Minimum clearance height
                - max_clearance: Maximum clearance height
                - peak_time: Time at which peak clearance occurs (0-1)
            lb: Lower bound for the constraint
            ub: Upper bound for the constraint
        """
        super().__init__(name=name,
                         is_equality=False,
                         lb=lb,
                         ub=ub,
                         index_key=index_key)

        self.frame = frame
        self.robot = robot
        self.num_nodes = parameters["num_nodes"]
        self.parameters = parameters
        
        # Extract clearance parameters with defaults
        self.min_clearance = parameters.get("min_clearance", 0.0)
        self.max_clearance = parameters.get("max_clearance", 0.075)
        self.peak_time = parameters.get("peak_time", 0.75)

        self.create_constraint()

    def create_constraint(self):
        """Create the casadi function for the constraint."""
        nq = self.robot.model.nq

        q = ca.SX.sym("q", nq)
        t = ca.SX.sym("t", 1)  # Time parameter

        frame_id = self.robot.get_frame_id(self.frame)

        # Update the forward kinematics
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        # Get the frame position
        frame_pos = self.robot.cdata.oMf[frame_id].translation
        clearance = frame_pos[2]  # Z position in 3D case
        
        # Calculate desired clearance using CasADi
        desired_clearance = self._calculate_desired_clearance(t)
        
        constraint_value = clearance - desired_clearance
            
        self.constraint = ca.Function(
            self.name + "_swing_traj_constraint", 
            [q, t], [constraint_value],
            ["q", "t"], ["value"]
        )

    def _calculate_desired_clearance(self, t):
        """Calculate desired clearance using parabolic trajectory."""
        # Ensure peak_time is valid
        if not (0 < self.peak_time < 1):
            raise ValueError("peak_time must be between 0 and 1 (exclusive)")
        
        # Calculate parabolic trajectory
        a = -(self.max_clearance - self.min_clearance) / (
            self.peak_time * (1 - self.peak_time))
        desired_clearance = a * (t - self.peak_time)**2 + self.max_clearance
        
        return desired_clearance

    def constraint_function(self, x, u, S, node_idx):
        """Call the constraint function."""
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        
        # Normalize time to [0, 1]
        t = node_idx / float(self.num_nodes - 1)

        return self.constraint(q, t)


# Legacy function for backward compatibility
def clearance_bounds_parabolic(t: float, min_clearance: float = 0.0,
                              max_clearance: float = 0.075,
                              peak_time: float = 0.75) -> tuple:
    """Parabolic clearance bounds with configurable peak time.

    Args:
        t: Normalized time in [0, 1]
        min_clearance: Clearance at the start and end of the swing
        max_clearance: Peak clearance
        peak_time: Time at which peak occurs, must be in (0, 1)

    Returns:
        A tuple (lower_bound, upper_bound)
    """
    if not (0 < peak_time < 1):
        raise ValueError("peak_time must be between 0 and 1 (exclusive)")

    # Recenter parabola around peak_time
    a = -(max_clearance - min_clearance) / (peak_time * (1 - peak_time))
    clearance = a * (t - peak_time)**2 + max_clearance
    return clearance, clearance + 0.05


