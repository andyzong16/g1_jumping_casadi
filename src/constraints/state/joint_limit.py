from typing import Dict, List, Union
from src.constraints.base import StateConstraint
from src.robot import Robot
import numpy as np

class JointLimitConstraints(StateConstraint):
    """Joint limits."""

    def __init__(self, name: str, robot: Robot, index_key: Dict):
        """Initialize the joint limits."""
        base_size = robot.PLANAR_FLOATING_POS if robot.planar else robot.FLOATING_POS
        super().__init__(name=name,
                         is_equality=False,
                         lb=robot.model.lowerPositionLimit[base_size:],
                         ub=robot.model.upperPositionLimit[base_size:],
                         index_key=index_key)

        self.robot = robot
        self.base_size = base_size

    def constraint_function(self, x, S):
        """Return the joint positions to be constrainted."""
        if self.robot.planar:
            return x[self.index_key["q"][0] + self.robot.PLANAR_FLOATING_POS:self.index_key["q"][1]]
        else:
            return x[self.index_key["q"][0] + self.robot.FLOATING_POS:self.index_key["q"][1]]
    
    def set_joint_limits(self, joint_names: Union[str, List[str]], 
                        lb: Union[float, List[float]], 
                        ub: Union[float, List[float]]):
        """
        Set custom limits for specific joints by name.
        
        Args:
            joint_names: Name(s) of the joint(s) to modify
            lb: Lower bound(s) for the joint(s)
            ub: Upper bound(s) for the joint(s)
        """
        if isinstance(joint_names, str):
            joint_names = [joint_names]
        if isinstance(lb, (int, float)):
            lb = [lb] * len(joint_names)
        if isinstance(ub, (int, float)):
            ub = [ub] * len(joint_names)
        
        for joint_name, lower, upper in zip(joint_names, lb, ub):
            try:
                # Find the joint index in the model
                joint_id = self.robot.model.getJointId(joint_name)
                
                # Convert to actuated joint index (subtract base DOF)
                actuated_joint_idx = joint_id - self.base_size
                
                if 0 <= actuated_joint_idx < len(self.lower_bound):
                    self.lower_bound[actuated_joint_idx] = lower
                    self.upper_bound[actuated_joint_idx] = upper
                    print(f"Set limits for {joint_name}: [{lower}, {upper}]")
                else:
                    print(f"Warning: Joint {joint_name} not found in actuated joints")
            except Exception as e:
                print(f"Error setting limits for joint {joint_name}: {e}")
    
    def set_joint_limits_by_index(self, joint_indices: Union[int, List[int]], 
                                 lb: Union[float, List[float]], 
                                 ub: Union[float, List[float]]):
        """
        Set custom limits for specific joints by actuated joint index.
        
        Args:
            joint_indices: Actuated joint index/indices to modify
            lb: Lower bound(s) for the joint(s)
            ub: Upper bound(s) for the joint(s)
        """
        if isinstance(joint_indices, int):
            joint_indices = [joint_indices]
        if isinstance(lb, (int, float)):
            lb = [lb] * len(joint_indices)
        if isinstance(ub, (int, float)):
            ub = [ub] * len(joint_indices)
        
        if len(lb) != len(joint_indices) or len(ub) != len(joint_indices):
            raise ValueError(f"Expected {len(joint_indices)} values for lb and ub")
        
        for joint_idx, lower, upper in zip(joint_indices, lb, ub):
            if 0 <= joint_idx < len(self.lower_bound):
                self.lower_bound[joint_idx] = lower
                self.upper_bound[joint_idx] = upper
                print(f"Set limits for joint {joint_idx}: [{lower}, {upper}]")
            else:
                print(f"Warning: Joint index {joint_idx} out of range [0, {len(self.lower_bound)-1}]")