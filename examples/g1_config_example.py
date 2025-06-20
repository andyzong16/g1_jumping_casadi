import os
import numpy as np
from src.robot import Robot
from src.optimizer import TrajectoryOptimizer
from src.trajectory_manager import TrajectoryManager
import pinocchio as pin
from src.hybrid_systems.config_parser import ConfigParser


def build_relabel_matrix_g1(model: pin.Model) -> np.ndarray:
    """
    Build a relabel (mirror symmetry) matrix R for the G1 humanoid model.
    Applies left/right swaps and sign flips to roll/yaw joints.

    Parameters
    ----------
    model : pin.Model
        Pinocchio model built with `free_floating=True`.

    Returns
    -------
    R : (nq, nq) numpy.ndarray
        Orthogonal permutation matrix such that q_mirrored = R @ q
    """
    nq = model.nq
    R = np.eye(nq)

    # ----------------------------
    # Fixed offset for floating base (7 DOF)
    # ----------------------------
    base_offset = 7

    # ----------------------------
    # LEG relabeling
    # ----------------------------
    # Joint ordering in legs (6 DOF each)
    # [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]
    left_leg = base_offset + np.array([0, 1, 2, 3, 4, 5])
    right_leg = base_offset + np.array([6, 7, 8, 9, 10, 11])

    tmp = R[left_leg, :].copy()
    R[left_leg, :] = R[right_leg, :]
    R[right_leg, :] = tmp

    # Sign flips: hip_roll, hip_yaw, ankle_roll
    # left and right roll/yaw
    flip_leg = base_offset + np.array([1, 2, 5, 7, 8, 11])
    R[flip_leg, :] *= -1

    # ----------------------------
    # ARM relabeling
    # ----------------------------
    # Starts after 12 leg joints + waist_yaw (1)
    arm_offset = base_offset + 12 + 1
    left_arm = arm_offset + np.array([0, 1, 2, 3])
    right_arm = arm_offset + np.array([4, 5, 6, 7])

    tmp = R[left_arm, :].copy()
    R[left_arm, :] = R[right_arm, :]
    R[right_arm, :] = tmp

    # Sign flips: shoulder_roll, shoulder_yaw
    flip_arm = arm_offset + np.array([1, 2, 5, 6])  # left/right roll/yaw
    R[flip_arm, :] *= -1

    return R


def main():
    """Example using config file to create hybrid system."""
    
    # Setup robot
    repo_root = os.environ.get("AMBER_TRAJ_OPT")
    urdf_path = repo_root + "/rsc/g1/g1_21j.urdf"
    mesh_dir = repo_root + "/rsc/g1"

    config_path = "configs/standing_config.yaml"
    
    g1 = Robot(urdf_path=urdf_path, mesh_dir=mesh_dir)

    # Initial configuration
    q0 = pin.neutral(g1.model)

    q0[2] += 0.78686375

    # Build relabel matrix for G1
    R = build_relabel_matrix_g1(g1.model)

    frame_id = g1.get_frame_id("left_heel")
    pin.forwardKinematics(g1.model, g1.data, q0)
    pin.framesForwardKinematics(g1.model, g1.data, q0)
    desired_pos = g1.data.oMf[frame_id].translation
    desired_ori = g1.data.oMf[frame_id].rotation
    print("desired_pos: ", desired_pos)
    # Convert desired_ori to rpy
    desired_ori_rpy = pin.rpy.matrixToRpy(desired_ori)
    print("desired_ori_rpy: ", desired_ori_rpy)

    frame_id = g1.get_frame_id("right_heel")
    pin.forwardKinematics(g1.model, g1.data, q0)
    pin.framesForwardKinematics(g1.model, g1.data, q0)
    desired_pos = g1.data.oMf[frame_id].translation
    print("desired_pos: ", desired_pos)

    x0 = np.concatenate((q0, np.zeros(g1.nv)))
    
    # import pdb; pdb.set_trace()
    # Create hybrid system from config file
    
    
    # Load config and modify it to include the relabel matrix
    parser = ConfigParser(g1)
    config = parser.load_config(config_path)
    
    # Add relabel matrix to the edge configuration
    if 'edges' in config and len(config['edges']) > 0:
        config['edges'][0]['relabel_matrix'] = R.tolist()
    
    # Create hybrid system with modified config
    hybrid_system = parser.create_hybrid_system_from_config(
        config, x0, relabel_matrix={"impact": R}
    )
    
    # Export NLP to YAML file
    opti = TrajectoryOptimizer(robot=g1)
    opti.export_nlp(hybrid_system, "results/g1_nlp_export.yaml")
    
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
    traj_manager.visualize_trajectory(sol, save_path="results/g1_solution.png")

    # 3D visualization for each domain
    for domain_name, domain_data in sol.items():
        N = domain_data['x'].shape[1]
        dt = domain_data['S']/N
        print(f"Domain {domain_name}: {N} nodes, dt={dt:.3f}s")
        g1.display_trajectory(domain_data['x'], dt)


if __name__ == "__main__":
    main() 