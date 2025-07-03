
import os
import argparse

from src.g1_robot import G1Robot
from src.trajectory_manager import TrajectoryManager

parser = argparse.ArgumentParser(
    description='Load YAML solution and plot Bezier trajectories for mixed constraints'
)
parser.add_argument(
    '--solution-path',
    default='results/single_support_config_solution.yaml',
    help='Path to YAML solution file'
)
parser.add_argument(
    '--config-path',
    default='configs/single_support_config.yaml',
    help='Path to config file containing mixed virtual constraint settings'
)

parser.add_argument('--robot',
                    default='g1',
                    help='Robot name.')

parser.add_argument(
    '--output-dir',
    default='results',
    help='Output directory for plots'
)
args = parser.parse_args()

if args.robot != 'g1':
    raise ValueError('Only the G1 is supported for plotting right now.')

# TODO: Make robot agnostic
# Setup robot
repo_root = os.environ.get("AMBER_TRAJ_OPT")
urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
mesh_dir = repo_root + "/rsc/g1"

robot = G1Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)

traj_manager = TrajectoryManager(robot)

save_path = repo_root + "/results/"
traj_manager.plot_from_yaml(args.solution_path, save_path)