import os
import numpy as np
from src.robot import Robot
from src.optimizer import TrajectoryOptimizer
import pinocchio as pin
from src.hybrid_systems.single_support import create_single_support_domain, create_edge
from src.hybrid_systems.hybrid_systems import HybridSystem

repo_root = os.environ.get("AMBER_TRAJ_OPT")



if repo_root is not None:
    print("AMBER_TRAJ_OPT =", repo_root)
    urdf_path = repo_root + "/rsc/amber.urdf"
    mesh_dir = repo_root + "/rsc"  # Point to rsc directory, not mesh subdirectory
else:
    print("AMBER_TRAJ_OPT is not set")
    raise SystemExit

## Create the robot from the URDF
amber = Robot(urdf_path=repo_root + "/rsc/amber.urdf", mesh_dir=repo_root + "/rsc", planar=True)



def relabel_joint_matrix_5link():
    """
    Returns an (8, 8) relabel matrix for a 5-link planar walker.
    Assumes joint ordering:
        [x, z, sin(θ), cos(θ), q_hip_R, q_knee_R, q_hip_L, q_knee_L]
    Only the last 4 joint values are relabeled (legs swapped).
    """
    R_joint = np.eye(8)

    # Swap hip_R (index 4) <-> hip_L (index 6)
    R_joint[[4, 6], :] = R_joint[[6, 4], :]

    # Swap knee_R (index 5) <-> knee_L (index 7)
    R_joint[[5, 7], :] = R_joint[[7, 5], :]

    return R_joint



## create the hybrid system
# Create domains
N = 20
x0 = np.concatenate((pin.neutral(amber.model), np.zeros(amber.nv)))
xf = x0
print(f"x0: {x0}")
single_support_domain = create_single_support_domain(amber, x0, num_nodes=N, stance_contact_frames=[])
single_support_domain.print_variable_idx_dict()
single_support_domain.print_constraints_table()
# impact_edge = create_impact_edge("single_support", "double_support")
impact_edge = create_edge(single_support_domain, single_support_domain, relabel_matrix=relabel_joint_matrix_5link())

# Create hybrid system
hybrid_system = HybridSystem()
hybrid_system.add_domain(single_support_domain)
hybrid_system.set_domain_sequence(["single_support"])
# hybrid_system.add_edge(impact_edge)

## Solve the optimization
# Create optimizer
opti = TrajectoryOptimizer(robot=amber)


sol, cost = opti.solve(x0, xf, hybrid_system)

## Check the viz and print
print(f"cost: {cost}")
print(f"total time: {sol["single_support"]["S"]}")

# print(f"x pos: {sol['single_support']['x'][0, :]}")
# print(f"y pos: {sol['single_support']['x'][1, :]}")
#
# print(f"x vel: {sol['single_support']['x'][8, :]}")
# print(f"y vel: {sol['single_support']['x'][9, :]}")
#
# print(f"state traj: {sol['single_support']['x']}")

# Viz
dt = sol["single_support"]["S"]/N
amber.display_trajectory(sol["single_support"]["x"], dt)

