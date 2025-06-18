import numpy as np
from src.robot import Robot
from src.optimizer import TrajectoryOptimizer
import pinocchio as pin

## Create the robot from the URDF
rabbit = Robot(urdf_path="/home/zolkin/AmberLab/traj_opt/rabbit.urdf", planar=True)

## Solve the optimization
# Create optimizer
opti = TrajectoryOptimizer(robot=rabbit, T=1.0, N=10)

x0 = np.concatenate((pin.neutral(rabbit.model), np.zeros(rabbit.nv)))
xf = x0
print(f"x0: {x0}")

sol = opti.solve(x0, xf)

## Check the viz
print("Printing solution!")
print(f"x: {sol["x"]}")
print(f"cost: {sol['cost']}")
print(f"success: {sol['success']}")