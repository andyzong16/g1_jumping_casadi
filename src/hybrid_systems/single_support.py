import numpy as np
from typing import List

from src.hybrid_systems.hybrid_systems import Domain, Edge, HybridSystem
from src.constraints.holonomic import HolonomicConstraint
from src.constraints.torque_limit import TorqueLimitConstraint
from src.constraints.velocity_limit import VelocityLimitConstraint

def create_single_support_domain(robot, num_nodes: int = 20, stance_contact_frames: List[str] = ["ankle_left"], swing_contact_frames: List[str] = ["ankle_right"]) -> Domain:
    """Create a single support domain."""

    # add basic state, input and dynamics constraints

    domain = Domain(name="single_support", num_nodes=num_nodes, robot=robot, contact_frames=stance_contact_frames)
    torque_limit_constraint = TorqueLimitConstraint(name="torque_limit", lb=-1*np.ones(robot.nv), ub=np.ones(robot.nv),index_key=domain.index_key)
    velocity_limit_constraint = VelocityLimitConstraint(name="velocity_limit", robot=robot, lb=-1*np.ones(robot.nv), ub=np.ones(robot.nv),index_key=domain.index_key)
    domain.add_constraint(torque_limit_constraint, "all")
    domain.add_constraint(velocity_limit_constraint, "all")

    # loop through contact frames and add holonomic constraints
#     for frame in stance_contact_frames:
#         holonomic_constraint = HolonomicConstraint(name="holonomic", robot=robot, frame=frame)
#         domain.add_constraint(holonomic_constraint, "all")

     # add unilateral constraints for guard?
#     for frame in swing_contact_frames:
#         unilateral_constraint = UnilateralConstraint(name="unilateral", robot=robot, frame=frame)
#         domain.add_constraint(unilateral_constraint, "all")

    return domain