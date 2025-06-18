import os
import numpy as np
from src.robot import Robot
from src.optimizer import TrajectoryOptimizer
import pinocchio as pin
from src.hybrid_systems import Domain, Edge, HybridSystem
from src.constraints.holonomic import HolonomicConstraint
from src.constraints.torque_bounds import TorqueLimitConstraint
repo_root = os.environ.get("AMBER_TRAJ_OPT")

def create_single_support_domain(robot, num_nodes: int = 20) -> Domain:
    """Create a single support domain."""
    # holonomic_constraint = HolonomicConstraint(name="holonomic", robot=robot, frame="ankle_left")
    torque_limit_constraint = TorqueLimitConstraint(name="torque_limit", lb=-1*np.ones(amber.nv), ub=np.ones(amber.nv))
    # constraints.append(holonomic_constraint)
    # constraints.append(torque_limit_constraint)
    domain = Domain(name="single_support", num_nodes=num_nodes, robot=robot, contact_frames=["ankle_left"])
    # domain.add_constraint(holonomic_constraint, [0])
    domain.add_constraint(torque_limit_constraint, "all")
    return domain


if repo_root is not None:
    print("AMBER_TRAJ_OPT =", repo_root)
    urdf_path = repo_root + "/rsc/amber.urdf"
    mesh_dir = repo_root + "/rsc"  # Point to rsc directory, not mesh subdirectory
else:
    print("AMBER_TRAJ_OPT is not set")
    raise SystemExit

## Create the robot from the URDF
amber = Robot(urdf_path=repo_root + "/rsc/amber.urdf", mesh_dir=repo_root + "/rsc", planar=True)


## create the hybrid system
# Create domains
single_support_domain = create_single_support_domain(amber, num_nodes=10)
single_support_domain.print_constraints_table()
single_support_domain.print_variable_idx_dict()
# impact_edge = create_impact_edge("single_support", "double_support")

# Create hybrid system
hybrid_system = HybridSystem()
hybrid_system.add_domain(single_support_domain)
# hybrid_system.add_edge(impact_edge)

## Solve the optimization
# Create optimizer
opti = TrajectoryOptimizer(robot=amber, T=1.0, N=10)

x0 = np.concatenate((pin.neutral(amber.model), np.zeros(amber.nv)))
xf = x0
print(f"x0: {x0}")

sol = opti.solve(x0, xf)

## Check the viz and print
print("Solution!")
print(f"x: {sol['x']}")
print(f"cost: {sol['cost']}")

# Viz
x = sol["x"]
q = x[:amber.nq, 0]
print(f"q: {q}")
# amber.display_configuration(q)
amber.display_trajectory(sol["x"], 0.1)
