import os
import numpy as np
from src.robot import Robot
from src.optimizer import TrajectoryOptimizer
import pinocchio as pin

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

## Solve the optimization
# Create optimizer
opti = TrajectoryOptimizer(robot=amber, T=1.0, N=10)

x0 = np.concatenate((pin.neutral(amber.model), np.zeros(amber.nv)))
xf = x0
print(f"x0: {x0}")

sol = opti.solve(x0, xf)

## Check the viz and print
print("Solution!")
print(f"x: {sol["x"]}")
print(f"cost: {sol['cost']}")

# Viz
x = sol["x"]
q = x[:amber.nq, 0]
print(f"q: {q}")
# amber.display_configuration(q)
amber.display_trajectory(sol["x"], 0.1)
