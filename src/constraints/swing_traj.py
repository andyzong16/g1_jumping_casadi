from typing import Dict, Callable

import casadi as ca
import pinocchio.casadi as cpin
from src.constraints.constraints import StateConstraint
from src.robot import Robot


class SwingTrajectoryConstraint(StateConstraint):
    """Swing trajectory constraint for foot clearance and step size."""

    def __init__(self, name: str, robot: Robot, frame: str, 
                 index_key: Dict, lb_func: Callable, ub_func: Callable,
                 constraint_type: str = "clearance"):
        """Initialize the swing trajectory constraint.
        
        Args:
            name: Constraint name
            robot: Robot object
            frame: Frame name (e.g., "left_toe", "right_toe")
            index_key: State indexing dictionary
            lb_func: Function that returns lower bound (t) -> lb
            ub_func: Function that returns upper bound (t) -> ub
            constraint_type: Type of constraint ("clearance" or "step_size")
        """
        # Get initial bounds at t=0
        lb_init = lb_func(0.0)
        ub_init = ub_func(0.0)
        
        super().__init__(name=name,
                         is_equality=False,
                         lb=lb_init,
                         ub=ub_init,
                         index_key=index_key)

        self.frame = frame
        self.robot = robot
        self.lb_func = lb_func
        self.ub_func = ub_func
        self.constraint_type = constraint_type
        self.constraint = None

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

        if self.constraint_type == "clearance":
            # For clearance, we care about the Z position (height)
            # In planar case, this would be Y position
            if self.robot.planar:
                clearance = frame_pos[1]  # Y position in planar case
            else:
                clearance = frame_pos[2]  # Z position in 3D case
            constraint_value = clearance
            
        elif self.constraint_type == "step_size":
            # For step size, we care about the X position (forward distance)
            # In planar case, this would be X position
            step_size = frame_pos[0]  # X position
            constraint_value = step_size
            
        else:
            raise ValueError(f"Unknown constraint_type: "
                           f"{self.constraint_type}")

        self.constraint = ca.Function(
            self.name + "_swing_traj_constraint", 
            [q, t], [constraint_value],
            ["q", "t"], ["value"]
        )

    def constraint_function(self, x, S):
        """Call the constraint function."""
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        
        # For now, we'll use a fixed time value
        # In practice, you might want to pass the actual time from the domain
        t = 0.0  # This could be made configurable
        
        return self.constraint(q, t)

    def get_bounds(self):
        """Get the current bounds based on time."""
        # For now, return the initial bounds
        # In practice, you might want to update these based on the current time
        lb = self.lb_func(0.0)
        ub = self.ub_func(0.0)
        return lb, ub

    def update_bounds(self, t: float):
        """Update bounds based on current time."""
        self.lb = self.lb_func(t)
        self.ub = self.ub_func(t)


# Example usage functions for bounds
def clearance_bounds_parabolic(t: float, min_clearance: float = 0.1, 
                              max_clearance: float = 0.3) -> tuple:
    """Parabolic clearance bounds that peak at the middle of swing."""
    # Simple parabolic function: peak at t=0.5
    clearance = (min_clearance + 
                (max_clearance - min_clearance) * 4 * t * (1 - t))
    return clearance, clearance + 0.05  # Small tolerance


def step_size_bounds_linear(t: float, start_pos: float = 0.0, 
                           end_pos: float = 0.5) -> tuple:
    """Linear step size bounds from start to end position."""
    current_pos = start_pos + t * (end_pos - start_pos)
    return current_pos - 0.02, current_pos + 0.02  # Small tolerance
