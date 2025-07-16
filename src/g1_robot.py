import numpy as np
import pinocchio as pin
from typing import Union, List
import yaml
from .robot import Robot


class G1Robot(Robot):
    """G1 humanoid robot class with platform-specific functionality."""
    
    def __init__(self, urdf_path, mesh_dir, planar=False):
        super().__init__(urdf_path, mesh_dir, planar)
        
        # Initialize G1-specific joint group indices
        self._init_g1_joint_group_indices()
        
        # Build relabel matrix for G1
        self.relabel_matrix = self._build_relabel_matrix()
    
    def _init_g1_joint_group_indices(self):
        """Initialize indices for G1 joint groups (arms, legs, etc.)."""
        base_size = 2 #ignore world and root joint
        # G1-specific joint names
        arm_joint_names = [
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
            "left_elbow_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint", 
            "right_shoulder_yaw_joint", "right_elbow_joint"
        ]
        
        leg_joint_names = [
            "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
            "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
            "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
            "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint"
        ]
        
        waist_joint_names = ["waist_yaw_joint"]

        swing_knee_joint_names = ["left_knee_joint"]
        
        # Find indices for each joint group
        self.arm_idx = []
        self.leg_idx = []
        self.waist_idx = []
        self.swing_knee_idx = []

        for joint_name in arm_joint_names:
            try:
                joint_id = self.model.getJointId(joint_name)
                actuated_joint_idx = joint_id - base_size
                if 0 <= actuated_joint_idx < self.nj_act:
                    self.arm_idx.append(actuated_joint_idx)
            except:
                pass
        
        for joint_name in leg_joint_names:
            try:
                joint_id = self.model.getJointId(joint_name)
                actuated_joint_idx = joint_id - base_size
                if 0 <= actuated_joint_idx < self.nj_act:
                    self.leg_idx.append(actuated_joint_idx)
            except:
                pass
        
        for joint_name in waist_joint_names:
            try:
                joint_id = self.model.getJointId(joint_name)
                actuated_joint_idx = joint_id - base_size
                if 0 <= actuated_joint_idx < self.nj_act:
                    self.waist_idx.append(actuated_joint_idx)
            except:
                pass

        for joint_name in swing_knee_joint_names:
            try:
                joint_id = self.model.getJointId(joint_name)
                actuated_joint_idx = joint_id - base_size
                if 0 <= actuated_joint_idx < self.nj_act:
                    self.swing_knee_idx.append(actuated_joint_idx)
            except:
                pass
        
        print(f"G1: Found {len(self.arm_idx)} arm joints, {len(self.leg_idx)} leg joints, {len(self.waist_idx)} waist joints")
        if self.arm_idx:
            print(f"G1 Arm joint indices: {self.arm_idx}")
        if self.leg_idx:
            print(f"G1 Leg joint indices: {self.leg_idx}")
        if self.waist_idx:
            print(f"G1 Waist joint indices: {self.waist_idx}")
        if self.swing_knee_idx:
            print(f"G1 Swing knee joint indices: {self.swing_knee_idx}")

    def _build_relabel_matrix(self) -> np.ndarray:
        """
        Build a relabel (mirror symmetry) matrix R for the G1 humanoid model.
        Applies left/right swaps and sign flips to roll/yaw joints.

        Returns
        -------
        R : (nq, nq) numpy.ndarray
            Orthogonal permutation matrix such that q_mirrored = R @ q
        """
        nv = self.model.nv
        R = np.eye(nv)

        # ----------------------------
        # Fixed offset for floating base 6 DOF
        # ----------------------------
        #y,r,y need to be negated
        base_offset = 6
        R[1,1] = -1 #y
        R[3,3] = -1 #r
        R[5,5] = -1 #y

        #ignore the first corrdinate
        # for v, x,y,z,roll,pitch,yaw
        # idx_y = 2
        # idx_roll=4
        # idx_yaw=6
        # R[idx_y,idx_y] = -1
        # R[idx_roll,idx_roll] = -1
        # R[idx_yaw,idx_yaw] = -1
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

        # flip waist yaw
        R[base_offset + 12, :] *= -1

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
    
    def get_relabel_matrix(self) -> np.ndarray:
        """Get the relabel matrix for G1."""
        return self.relabel_matrix 
    
    def export_relabel_matrix(self, output_path="results/g1_relabel_matrix.yaml", 
                             key_name="relabel_matrix", precision=6):
        """
        Build and export the relabel matrix to a YAML file with improved formatting.
        """
        R = self._build_relabel_matrix()
        # Optionally round for compactness
        R_rounded = np.round(R, precision)
        # Convert to list for YAML
        R_serializable = R_rounded.tolist()
        # Structure as a dict for a top-level key
        data = {key_name: R_serializable}
        with open(output_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
        print(f"Relabel matrix exported to {output_path} (key: {key_name})")



