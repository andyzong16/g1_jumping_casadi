import os

import numpy as np
import pinocchio as pin

from src.robot import Robot
from src.constraints.dynamics import DynamicsConstraint

def integrate_dynamics(dynamics, x0, u, F):
    N = 10
    dt = 0.05
    traj = np.zeros((x0.shape[0], N))
    q = x0[:28]
    v = x0[28:]
    for i in range(N):
        res = dynamics.discrete_dynamics(q=q, v=v, u=u, dt=dt,
                                         left_toe_forces=F[0],
                                         left_heel_forces=F[1],
                                         right_toe_forces=F[2],
                                         right_heel_forces=F[3])
        # res = dynamics.discrete_dynamics(q=q, v=v, u=u, dt=dt)
        traj[:, i] = res["xkp1"].full().squeeze()
        q = traj[:28, i]
        v = traj[28:, i]

    return traj

repo_root = os.environ.get("AMBER_TRAJ_OPT")

if repo_root is not None:
    print("AMBER_TRAJ_OPT =", repo_root)
    urdf_path = repo_root + "/rsc/amber.urdf"
    mesh_dir = repo_root + "/rsc"
else:
    print("AMBER_TRAJ_OPT is not set")
    raise SystemExit

# Create the robot from the URDF
robot = Robot(
    urdf_path=repo_root + "/rsc/g1/g1_21j.urdf",
    mesh_dir=repo_root + "/rsc/g1",
    planar=False
)

num_nodes = 10
stance_contact_frames = ["left_toe", "left_heel", "right_toe", "right_heel"]
index_key = {}
index_key["u"] = (0, 21)
index_key[stance_contact_frames[0]] = (21, 24)
dynamics_constraint = DynamicsConstraint(name="dynamics_constraint", robot=robot, index_key=index_key,
                                         parameters={"nodes":num_nodes, "contact_frames":stance_contact_frames})

q0 = pin.neutral(robot.model)
v0 = np.zeros(robot.model.nv)

x0 = np.concatenate([q0, v0])

u = np.zeros(robot.nj_act)
F = [np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)]
for i in range(len(F)):
    F[i][0] = 0
    F[i][1] = 0
    F[i][2] = 1


traj = integrate_dynamics(dynamics_constraint, x0, u, F)
print(f"traj: {traj}")

# amber.display_configuration(q0)
robot.display_trajectory(traj, 0.05)

input("press enter to continue")
