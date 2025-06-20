import os
import numpy as np
from src.robot import Robot
from src.optimizer import TrajectoryOptimizer
from src.trajectory_manager import TrajectoryManager
import pinocchio as pin
from src.hybrid_systems.config_parser import (
    create_hybrid_system_from_config_file
)


def main():
    """Example using config file to create hybrid system."""
    
    # Setup robot
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
    mesh_dir = repo_root + "/rsc/g1"
    
    g1 = Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)
    
    # Initial configuration
    q0 = pin.neutral(g1.model)
    frame_id = g1.get_frame_id("right_toe")
    pin.forwardKinematics(g1.model, g1.data, q0)
    pin.framesForwardKinematics(g1.model, g1.data, q0)
    desired_pos = g1.data.oMf[frame_id].translation
    desired_ori = g1.data.oMf[frame_id].rotation
    print("desired_pos: ", desired_pos)
    #convert desired_ori to rpy
    desired_ori_rpy = pin.rpy.matrixToRpy(desired_ori)
    print("desired_ori_rpy: ", desired_ori_rpy)

    frame_id = g1.get_frame_id("right_heel")
    pin.forwardKinematics(g1.model, g1.data, q0)
    pin.framesForwardKinematics(g1.model, g1.data, q0)
    desired_pos = g1.data.oMf[frame_id].translation
    print("desired_pos: ", desired_pos)



    x0 = np.concatenate((q0, np.zeros(g1.nv)))
    
    # Create hybrid system from config file
    config_path = "configs/single_support_config.yaml"
    hybrid_system = create_hybrid_system_from_config_file(
        config_path, g1, x0
    )
    
    # Print system information
    print("\n=== Hybrid System Created from Config ===")
    hybrid_system.print_domain_and_edges()
    
    # Print domain details
    for domain_name, domain in hybrid_system.domains.items():
        print(f"\n=== Domain: {domain_name} ===")
        domain.print_variable_idx_dict()
        domain.print_constraints_table()
        domain.print_costs_table()
    
    # Create optimizer and solve
    opti = TrajectoryOptimizer(robot=g1)
    sol, cost = opti.solve(hybrid_system)
    
    print("\nOptimization completed!")
    print(f"Cost: {cost}")
    
    traj_manager = TrajectoryManager(g1)
#     traj_manager.export_trajectory(sol, filename="results/g1_solution.yaml")
#     traj_manager.visualize_trajectory(sol, save_path="results/g1_solution.png")
    # 3D visualization for each domain
    for domain_name, domain_data in sol.items():
        N = domain_data['x'].shape[1]
        dt = domain_data['S']/N
        print(f"Domain {domain_name}: {N} nodes, dt={dt:.3f}s")
        g1.display_trajectory(domain_data['x'], dt)



if __name__ == "__main__":
    main() 