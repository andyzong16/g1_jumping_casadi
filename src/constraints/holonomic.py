import casadi as ca
import pinocchio as pin

from src import Constraint, StateConstraint
from src import Robot


class HolonomicConstraint(StateConstraint):
    """Holonomic constraint."""

    def __init__(self, name: str, robot: Robot, frame: str):
        """Initialize the holonomic constraint."""
        super().__init__(name=name,
                         is_equality=True,
                         lb=0,
                         ub=0,)

        self.frame = frame
        self.robot = robot

        self.constraint = None

        self.create_constraint()

    def create_constraint(self):
        """Create the casadi function for the constraint."""
        nq = self.robot.model.nq
        nv = self.robot.model.nv

        q = ca.SX.sym("q", nq)
        v = ca.SX.sym("v", nv)

        frame_id = self.robot.get_frame_id(self.frame)

        # Update the forward kinematics
        pin.forwardKinematics(self.robot.model, self.robot.data, q, v)

        # Get the frame velocity
        frame_vel = pin.getFrameVelocity(self.robot.model, self.robot.data, frame_id, pin.LOCAL)

        # Setup the constraint
        self.constraint = ca.Function(self.name + "_holonomic_constraint", [q, v], [frame_vel.linear],
                                      ["q", "v"], ["frame_vel"])

    def constraint_function(self, x, u, S):
        """Call the constraint function."""
        q = x[:self.robot.model.nq]
        v = x[self.robot.model.nq:]
        return self.constraint(q, v)
