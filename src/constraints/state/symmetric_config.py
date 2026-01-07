from typing import Dict
import casadi as ca
import numpy as np
from src.robot import Robot
from src.constraints.base import StateConstraint, ConstraintType
from src.utils.math import quat_from_euler_xyz, euler_xyz_from_quat

class SymmetricConfig(StateConstraint):
    def __init__(self, name: str, robot: Robot, index_key: Dict, 
                 relabel_matrix: np.ndarray, joints: list[int], parameters: Dict, relaxation: float = 0.015):
        
        self.joints = joints

        lb = -relaxation*np.ones(robot.nj_act)
        ub = relaxation*np.ones(robot.nj_act)

        if self.joints is not None:
            lb = lb[self.joints]
            ub = ub[self.joints]

        super().__init__(name=name,
                         is_equality=False,
                         lb=lb,
                         ub=ub,
                         index_key=index_key,
                         parameters=parameters)
        
        self.robot = robot
        self.relabel_matrix = relabel_matrix

        self.constraint = None
        self.create_constraint()

    def _get_constraint_type(self) -> ConstraintType:
        return ConstraintType.STATE
    
    def create_constraint(self):
        nq = self.robot.model.nq
        q = ca.SX.sym("q", nq)

     
        q_relabel = self.relabel_matrix[-self.robot.nj_act:,-self.robot.nj_act:] @ q[-self.robot.nj_act:]

        config_diff = q_relabel - q[-self.robot.nj_act:]

        if self.joints is not None:
            config_diff = config_diff[self.joints]


        self.constraint = ca.Function("symmetric_config", [q], [config_diff],
                                      ["q"], ["config_diff"])
        
        
    def constraint_function(self, x, S):
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        return self.constraint(q)