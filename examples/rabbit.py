from src.robot import Robot
from src.optimizer import TrajectoryOptimizer
import pinocchio as pin

## Create the robot from the URDF
rabbit = Robot(urdf_path="/home/zolkin/AmberLab/traj_opt/rabbit.urdf")

## Solve the optimization
# Create optimizer
opti = TrajectoryOptimizer(robot=rabbit, T=1.0, N=10)

x0 = pin.neutral(rabbit.model)
xf = x0

opti.solve(x0, xf)

## Check the viz