import os
import numpy as np
from src.robot import Robot
from src.optimizer import TrajectoryOptimizer
from src.trajectory_manager import TrajectoryManager
import pinocchio as pin
from src.hybrid_systems.single_support import create_single_support_domain, create_edge
from src.hybrid_systems.hybrid_systems import HybridSystem


repo_root = os.environ.get("AMBER_TRAJ_OPT")
urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
mesh_dir = repo_root + "/rsc/g1"

g1 = Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)

q0 = pin.neutral(g1.model)
x0 = np.concatenate((q0, np.zeros(g1.nv)))
# g1.display_configuration(q0)

N = 5
# check where the foot position is
frame_id = g1.get_frame_id("right_toe")
pin.forwardKinematics(g1.model, g1.data, q0)
desired_pos = g1.data.oMf[frame_id].translation
print("desired_pos: ", desired_pos)

single_support_domain = create_single_support_domain(g1, x0, num_nodes=N, stance_contact_frames=["right_toe"], desired_pos={"right_toe": desired_pos})
single_support_domain.print_variable_idx_dict()
single_support_domain.print_constraints_table()

# import pdb; pdb.set_trace()ybrid_system = HybridSystem()
hybrid_system = HybridSystem()
hybrid_system.add_domain(single_support_domain)
hybrid_system.set_domain_sequence(["single_support"])

opti = TrajectoryOptimizer(robot=g1)

# g1.display_configuration(x0[:g1.nq])

sol, cost = opti.solve(hybrid_system)


# # Print results
# print(f"cost: {cost}")
# print(f"total time: {sol['single_support']['S']}")

# print(f"x vel: {sol['single_support']['x']}")

# print(f"input traj: {sol['single_support']['u']}")

# # Viz
# dt = sol["single_support"]["S"]/N

traj_manager = TrajectoryManager(g1)
# traj_manager.visualize_trajectory(sol, save_path="results/g1_solution.png")

# 3D visualization for each domain
for domain_name, domain_data in sol.items():
    N = domain_data['x'].shape[1]
    dt = domain_data['S']/N
    g1.display_trajectory(domain_data['x'], dt)
# g1.display_trajectory(sol["single_support"]["x"], dt)