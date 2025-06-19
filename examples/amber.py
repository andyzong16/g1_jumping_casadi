import os
import numpy as np
from src.robot import Robot
from src.optimizer import TrajectoryOptimizer
from src.trajectory_manager import TrajectoryManager
import pinocchio as pin
from src.hybrid_systems.single_support import create_single_support_domain, create_edge
from src.hybrid_systems.hybrid_systems import HybridSystem

repo_root = os.environ.get("AMBER_TRAJ_OPT")

if repo_root is not None:
    print("AMBER_TRAJ_OPT =", repo_root)
    urdf_path = repo_root + "/rsc/amber.urdf"
    mesh_dir = repo_root + "/rsc"  
else:
    print("AMBER_TRAJ_OPT is not set")
    raise SystemExit

# Create the robot from the URDF
amber = Robot(
    urdf_path=repo_root + "/rsc/amber/amber.urdf", 
    mesh_dir=repo_root + "/rsc/amber", 
    planar=True
)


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




# Create domains
N = 20
q0 = pin.neutral(amber.model)
# theta = -np.pi/2
# q0[2] = np.cos(theta)
# q0[3] = np.sin(theta)

v0 = np.zeros(amber.nv)
# v0[0] = 10
v0[1] = 1
x0 = np.concatenate((q0, v0))
xf = x0
print(f"x0: {x0}")
single_support_domain = create_single_support_domain(amber, x0, num_nodes=N, stance_contact_frames=["right_toe"])
single_support_domain.print_variable_idx_dict()
single_support_domain.print_constraints_table()


# add bound on torso angle
# default_joint_limit_lb = amber.model.lowerPositionLimit[amber.FLOATING_POS:]
# default_joint_limit_ub = amber.model.upperPositionLimit[amber.FLOATING_POS:]

# single_support_domain.joint_limit_constraint.update_lower_bound(default_joint_limit_lb)

R = relabel_joint_matrix_5link()
impact = create_edge(single_support_domain, single_support_domain, relabel_matrix=R)

# edge = crea
# Create hybrid system
hybrid_system = HybridSystem()
hybrid_system.add_domain(single_support_domain)
hybrid_system.set_domain_sequence(["single_support"])
hybrid_system.add_edge(impact)
# Print hybrid system structure
print("\nHybrid System Configuration:")
hybrid_system.print_domain_and_edges()

# Create optimizer
opti = TrajectoryOptimizer(robot=amber)

# amber.display_configuration(x0[:8])

sol, cost = opti.solve(x0, xf, hybrid_system)

# Print results
print(f"cost: {cost}")
print(f"total time: {sol['single_support']['S']}")

# print(f"x pos: {sol['single_support']['x'][0, :]}")
# print(f"y pos: {sol['single_support']['x'][1, :]}")
#
# print(f"x vel: {sol['single_support']['x'][8, :]}")
# print(f"y vel: {sol['single_support']['x'][9, :]}")
#
# print(f"state traj: {sol['single_support']['x']}")

# Viz
dt = sol["single_support"]["S"]/N


# Create trajectory manager and export/visualize results
traj_manager = TrajectoryManager(amber)

# Create results directory if it doesn't exist
os.makedirs(repo_root + "/results", exist_ok=True)

# Prepare domain information for export
domain_info = {
    "single_support": {
        "contact_frames": single_support_domain.contact_frames
    }
}

# Export and visualize
# traj_manager.export_trajectory(sol, "results/amber_solution.yaml", domain_info)
# traj_manager.visualize_trajectory(sol, save_path="results/amber_solution.png")

# print("Results saved to results/ directory")

amber.display_trajectory(sol["single_support"]["x"], dt)
