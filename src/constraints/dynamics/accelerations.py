from typing import Dict, List, Union
import casadi as ca
import numpy as np
from src.constraints.base import Constraint, ConstraintType
from src.robot import Robot

class JointAcceleration(Constraint):
    def __init__(self, name: str, robot: Robot, index_key: Dict, 
                 joint_idx: Union[int, List[int]], 
                 lb: Union[float, np.ndarray] = None, 
                 ub: Union[float, np.ndarray] = None, 
                 parameters: Dict = None):
        super().__init__(name=name,
                         is_equality=False,
                         lb=lb,
                         ub=ub,
                         index_key=index_key,
                         parameters=parameters or {})
        
        self.robot = robot
        self.name = name
        self.index_key = index_key
        self.joint_idx = joint_idx
        
        # Convert single joint index to list for consistent handling
        if isinstance(self.joint_idx, int):
            self.joint_idx = [self.joint_idx]
        
        # Check if we have fixed time or variable time
        if "T" in self.parameters:
            self.fixed_time = True
        else:
            self.fixed_time = False

        self.create_constraint()

    def _get_constraint_type(self) -> ConstraintType:
        """Return dynamics constraint type."""
        return ConstraintType.ACCELERATIONS
    
    def create_constraint(self):
        """Create the casadi function for the acceleration constraint."""
        # Create symbolic variables
      
        nv = self.robot.model.nv
       

        vk = ca.SX.sym("vk", nv)
        vkp1 = ca.SX.sym("vkp1", nv)
        dt = ca.SX.sym("dt", 1)
        
        # Calculate accelerations for all specified joints
        accelerations = []
        for joint_idx in self.joint_idx:
            # Get the joint velocity (accounting for floating base)
            base_offset_vel = 6  # 6 DOF floating base
            vk_joint = vk[joint_idx + base_offset_vel]
            vkp1_joint = vkp1[joint_idx + base_offset_vel]
            
            # Calculate acceleration using finite differences
            ak = (vkp1_joint - vk_joint) / dt
            accelerations.append(ak)
        
        # Create the CasADi function
        self.constraint_func = ca.Function(
            f"{self.name}_acceleration_constraint",
            [vk, vkp1, dt],
            [ca.vertcat(*accelerations)],
            ["vk", "vkp1", "dt"],
            ["accelerations"]
        )

    def constraint_function(self, x_k, x_kp1, S):
        if self.fixed_time:
            dt = self.parameters["T"]/self.parameters["nodes"]
        else:
            dt = (S[self.index_key["T"][0]:self.index_key["T"][1]]
                  / self.parameters["nodes"])
        
        v_k = x_k[self.index_key["v"][0]:self.index_key["v"][1]]
        v_kp1 = x_kp1[self.index_key["v"][0]:self.index_key["v"][1]]
        
        # Use the CasADi function to compute accelerations
        accelerations = self.constraint_func(v_k, v_kp1, dt)
        
        return accelerations
    
    def evaluate(self, x_k, u, x_kp1, S):
        """Evaluate dynamics constraint: function(x_k, u, x_k+1, S)."""
        return self.constraint_function(x_k, x_kp1, S)    

