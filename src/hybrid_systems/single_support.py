import numpy as np
from typing import List, Callable

import pinocchio

from src.constraints.dynamics import DynamicsConstraint
from src.constraints.fixed_state import FixedStateConstraint
from src.hybrid_systems.hybrid_systems import Domain, Edge, HybridSystem
from src.constraints.holonomic import HolonomicConstraint
from src.constraints.impact import DiscreteMap
from src.constraints.torque_limit import TorqueLimitConstraint
from src.constraints.velocity_limit import VelocityLimitConstraint
from src.constraints.domain_time import DomainTimeConstraint

from src.constraints.joint_limit import JointLimitConstraints
from src.constraints.base_limit import BaseLimitConstraints
from src.constraints.friction_cone import FrictionConeConstraint

from src.cost.torque_cost import TorqueCost
from src.cost.configuration_cost import ConfigurationCost

def create_single_support_domain(robot, x0, num_nodes: int = 20, stance_contact_frames: List[str] = ["ankle_left"], desired_pos: dict[str, np.ndarray] = {}) -> Domain:
    """Create a single support domain."""

    # add basic state, input and dynamics constraints

    domain = Domain(name="single_support", num_nodes=num_nodes, robot=robot,
                    contact_frames=stance_contact_frames, x_guess=x0, force_dof=3)
    aux_vars = {"T":1}
    domain.index_key = domain.generate_variable_idx_dict(auxiliary_variables=aux_vars)
    torque_limit_constraint = TorqueLimitConstraint(name="torque_limit", lb=-1*np.ones(robot.nj_act),
                                                    ub=np.ones(robot.nj_act),index_key=domain.index_key)
    joint_limit_constraint = JointLimitConstraints(name="joint_limit", robot=robot, index_key=domain.index_key)
    base_lb = np.array([-1.4, -1, -0.5])
    base_ub = np.array([-1.25, 1, 0.5])
    #z,x,theta
    base_limit_constraint = BaseLimitConstraints(name="base_limit", robot=robot, index_key=domain.index_key, lower_bound=base_lb, upper_bound=base_ub)
    velocity_limit_constraint = VelocityLimitConstraint(name="velocity_limit", robot=robot, lb=-1*np.ones(robot.nj_act),
                                                        ub=np.ones(robot.nj_act),index_key=domain.index_key)
    dynamics_constraint = DynamicsConstraint(name="dynamics_constraint", robot=robot, index_key=domain.index_key,
                                             parameters={"nodes":num_nodes, "contact_frames":stance_contact_frames})
    ic_constraint = FixedStateConstraint(name="ic", x0=x0, index_key=domain.index_key)
#     ic_constraint = FixedStateConstraint(name="ic", x0=x0, index_key=domain.index_key)

    domain_time_bounds = DomainTimeConstraint(name="domain_time", min_time=1., max_time=1., index_key=domain.index_key)

    friction_cone_constraint = FrictionConeConstraint(name="friction_cone", robot=robot, index_key=domain.index_key,
                                                     parameters={"contact_frames":stance_contact_frames, "mu":0.5})

    domain.add_constraint(torque_limit_constraint, "all")
    domain.add_constraint(velocity_limit_constraint, "all")
    domain.add_constraint(dynamics_constraint, "all")
    domain.add_constraint(joint_limit_constraint, "all")
    # domain.add_constraint(base_limit_constraint, "all")
    domain.add_constraint(ic_constraint, [0])
    domain.add_constraint(domain_time_bounds, "all")

     # Example usage:
    torque_cost = TorqueCost(
     name="torque_minimization",
     weight=0.0,  # Adjust this weight to change the importance of torque minimization
     index_key=domain.index_key
     )

    config_cost = ConfigurationCost(
        name="configuration_cost",
        weight=1.0,
        q_goal=x0[:robot.nq],
        index_key=domain.index_key
    )

    # domain.add_cost(torque_cost, "all")  # Add to all nodes in the domain
    domain.add_cost(config_cost, "all")  # Add to all nodes in the domain

#     loop through contact frames and add holonomic constraints
#     for frame in stance_contact_frames:
#         holonomic_constraint = HolonomicConstraint(name="holonomic", robot=robot, frame=frame, index_key=domain.index_key, desired_pos=np.zeros(3))
#         domain.add_constraint(holonomic_constraint, "all")

     # add unilateral constraints for guard?
#     for frame in swing_contact_frames:
#         unilateral_constraint = UnilateralConstraint(name="unilateral", robot=robot, frame=frame)
#         domain.add_constraint(unilateral_constraint, "all")

    return domain



def create_edge(from_domain: Domain, to_domain: Domain, relabel_matrix: np.ndarray = None) -> Edge:
    """Create an edge between two domains."""

    impact_constraint = DiscreteMap(name="impact", robot=from_domain.robot, frame=to_domain.contact_frames[0], relabel_matrix=relabel_matrix, index_key=from_domain.index_key)
    edge =  Edge(name="impact", from_domain=from_domain, to_domain=to_domain, relabel_matrix=relabel_matrix)
    edge.add_constraint(impact_constraint)
    return edge