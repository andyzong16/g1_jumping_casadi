from typing import Dict, List
import numpy as np
import casadi as ca
import pinocchio.casadi as cpin
from src.constraints.base import StateConstraint
from src.robot import Robot


class CollisionConstraint(StateConstraint):
    """Collision constraint to prevent swing foot from colliding with obstacles."""

    def __init__(self, name: str, robot: Robot, frame: str, 
                 obstacle_position: List[float], obstacle_size: List[float],
                 index_key: Dict, safety_margin: float = 0.05):
        """Initialize the collision constraint.
        
        Args:
            name: Constraint name
            robot: Robot object
            frame: Frame name (e.g., "left_toe", "right_toe")
            obstacle_position: [x, y, z] position of obstacle center
            obstacle_size: [width, depth, height] dimensions of obstacle
            index_key: State indexing dictionary
            safety_margin: Additional safety margin around obstacle
        """
        self.frame = frame
        self.robot = robot
        self.obstacle_position = np.array(obstacle_position)
        self.obstacle_size = np.array(obstacle_size)
        self.safety_margin = safety_margin
        
        # Calculate obstacle bounds with safety margin
        half_size = self.obstacle_size / 2 + self.safety_margin
        self.obstacle_min = self.obstacle_position - half_size
        self.obstacle_max = self.obstacle_position + half_size
        
        # For collision constraint, we want the foot to be outside the obstacle
        # This means we need to ensure the foot position is NOT inside the 
        # obstacle bounds. We'll use a distance-based approach.
        
        super().__init__(name=name,
                         is_equality=False,
                         lb=np.array([0.0]),  # Distance should be > 0
                         ub=np.array([np.inf]),
                         index_key=index_key)

        self.constraint = None
        self.create_constraint()

    def create_constraint(self):
        """Create the casadi function for the constraint."""
        nq = self.robot.model.nq

        q = ca.SX.sym("q", nq)

        frame_id = self.robot.get_frame_id(self.frame)

        # Update the forward kinematics
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        # Get the frame position
        frame_pos = self.robot.cdata.oMf[frame_id].translation

        # Calculate minimum distance from frame to obstacle surface
        distance = self._calculate_distance_to_obstacle(frame_pos)
        
        self.constraint = ca.Function(
            self.name + "_collision_constraint", 
            [q], [distance],
            ["q"], ["distance"]
        )

    def _calculate_distance_to_obstacle(self, frame_pos):
        """Calculate the minimum distance from frame position to obstacle surface."""
        # Convert obstacle bounds to CasADi symbols
        obs_min = ca.DM(self.obstacle_min)
        obs_max = ca.DM(self.obstacle_max)
        
        # Clamp frame position to obstacle bounds
        clamped_pos = ca.fmax(obs_min, ca.fmin(obs_max, frame_pos))
        
        # Calculate distance from frame to clamped position
        distance = ca.norm_2(frame_pos - clamped_pos)
        
        return distance

    def constraint_function(self, x, S):
        """Call the constraint function."""
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        return self.constraint(q)


class SwingFootCollisionConstraint(StateConstraint):
    """Specialized collision constraint for swing foot with stair obstacle."""
    
    def __init__(self, name: str, robot: Robot, swing_frames: List[str],
                 stair_position: List[float] = [0.3, 0, 0.075], 
                 stair_size: List[float] = [0.4, 0.5, 0.15],
                 index_key: Dict = None, safety_margin: float = 0.05):
        """Initialize swing foot collision constraint.
        
        Args:
            name: Constraint name
            robot: Robot object
            swing_frames: List of swing foot frames (e.g., ["left_toe", "left_heel"])
            stair_position: [x, y, z] position of stair center
            stair_size: [width, depth, height] dimensions of stair
            index_key: State indexing dictionary
            safety_margin: Additional safety margin around stair
        """
        self.robot = robot
        self.swing_frames = swing_frames
        self.stair_position = np.array(stair_position)
        self.stair_size = np.array(stair_size)
        self.safety_margin = safety_margin
        
        # Calculate stair bounds with safety margin
        half_size = self.stair_size / 2 + self.safety_margin
        self.stair_min = self.stair_position - half_size
        self.stair_max = self.stair_position + half_size
        
        # One constraint per swing frame
        num_constraints = len(swing_frames)
        
        super().__init__(name=name,
                         is_equality=False,
                         lb=np.zeros(num_constraints),  # Distance should be > 0
                         ub=np.full(num_constraints, np.inf),
                         index_key=index_key)

        self.constraints = []
        self.create_constraints()

    def create_constraints(self):
        """Create casadi functions for each swing frame constraint."""
        nq = self.robot.model.nq
        q = ca.SX.sym("q", nq)

        # Update the forward kinematics
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        distances = []
        
        for frame in self.swing_frames:
            frame_id = self.robot.get_frame_id(frame)
            frame_pos = self.robot.cdata.oMf[frame_id].translation
            
            # Calculate distance from frame to stair surface
            distance = self._calculate_distance_to_stair(frame_pos)
            distances.append(distance)
            
            # Create individual constraint function
            constraint_func = ca.Function(
                f"{self.name}_{frame}_constraint", 
                [q], [distance],
                ["q"], ["distance"]
            )
            self.constraints.append(constraint_func)

    def _calculate_distance_to_stair(self, frame_pos):
        """Calculate the minimum distance from frame position to stair surface."""
        # Convert stair bounds to CasADi symbols
        stair_min = ca.DM(self.stair_min)
        stair_max = ca.DM(self.stair_max)
        
        # Clamp frame position to stair bounds
        clamped_pos = ca.fmax(stair_min, ca.fmin(stair_max, frame_pos))
        
        # Calculate distance from frame to clamped position
        distance = ca.norm_2(frame_pos - clamped_pos)
        
        return distance

    def constraint_function(self, x, S):
        """Call the constraint functions for all swing frames."""
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        
        results = []
        for constraint in self.constraints:
            result = constraint(q)
            results.append(result)
        
        return ca.vertcat(*results) 