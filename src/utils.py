import numpy as np
import logging
import time
from typing import Optional, List, Dict, Any
import meshcat
import meshcat.geometry as g
import meshcat.transformations as tf
import pinocchio as pin


class Logger:
    """Simple logger utility for trajectory optimization."""
    
    def __init__(self, name: str = "TrajOpt", level: int = logging.INFO):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        
        # Create console handler if it doesn't exist
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
    
    def info(self, message: str):
        """Log info message."""
        self.logger.info(message)
    
    def warning(self, message: str):
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log error message."""
        self.logger.error(message)
    
    def debug(self, message: str):
        """Log debug message."""
        self.logger.debug(message)


class RobotVisualizer:
    """Enhanced Meshcat visualizer for robot visualization."""
    
    def __init__(self, robot_model: Optional[pin.Model] = None, 
                 collision_model: Optional[pin.GeometryModel] = None,
                 visual_model: Optional[pin.GeometryModel] = None):
        self.vis = meshcat.Visualizer()
        self.vis.open()
        self.robot_model = robot_model
        self.collision_model = collision_model
        self.visual_model = visual_model
        
        # Initialize Pinocchio visualizer if models are provided
        if robot_model is not None:
            self.pin_viz = pin.visualize.MeshcatVisualizer(
                model=robot_model,
                collision_model=collision_model,
                visual_model=visual_model
            )
            self.pin_viz.initViewer()
            self.pin_viz.loadViewerModel("robot")
        else:
            self.pin_viz = None
    
    def visualize_robot_config(self, q: np.ndarray,
                              color: tuple = (0.8, 0.8, 0.8)):
        """Visualize robot in a specific configuration."""
        if self.pin_viz is not None:
            self.pin_viz.display(q)
        else:
            # Fallback to simple visualization
            self._simple_robot_viz(q, color)
    
    def _simple_robot_viz(self, q: np.ndarray, color: tuple):
        """Simple robot visualization using basic shapes."""
        self.vis.delete()
        
        # Create robot links
        for i in range(len(q)):
            link_length = 0.2
            link = g.Box([link_length, 0.05, 0.05])
            material = g.MeshLambertMaterial(color=color)
            
            # Position the link
            transform = tf.translation_matrix([i * link_length, 0, 0])
            self.vis[f"link_{i}"].set_object(link, material)
            self.vis[f"link_{i}"].set_transform(transform)
    
    def visualize_trajectory(self, q_traj: np.ndarray, dt: float = 0.01,
                            loop: bool = False):
        """Visualize a trajectory."""
        if self.pin_viz is not None:
            self.pin_viz.play(q_trajectory=q_traj.T, dt=dt, loop=loop)
        else:
            self._simple_trajectory_viz(q_traj, dt, loop)
    
    def _simple_trajectory_viz(self, q_traj: np.ndarray, dt: float,
                              loop: bool):
        """Simple trajectory visualization."""
        while True:
            for i, q in enumerate(q_traj.T):
                self._simple_robot_viz(q)
                time.sleep(dt)
            if not loop:
                break
    
    def add_point(self, name: str, position: np.ndarray,
                 color: tuple = (1.0, 0.0, 0.0), size: float = 0.05):
        """Add a point to the visualization."""
        sphere = g.Sphere(size)
        material = g.MeshLambertMaterial(color=color)
        transform = tf.translation_matrix(position)
        self.vis[name].set_object(sphere, material)
        self.vis[name].set_transform(transform)
    
    def add_line(self, name: str, start: np.ndarray, end: np.ndarray,
                color: tuple = (0.0, 1.0, 0.0), width: float = 0.01):
        """Add a line to the visualization."""
        # Create a thin cylinder for the line
        direction = end - start
        length = np.linalg.norm(direction)
        if length > 0:
            direction = direction / length
            
            # Create cylinder
            cylinder = g.Cylinder(length, width)
            material = g.MeshLambertMaterial(color=color)
            
            # Position and orient the cylinder
            center = (start + end) / 2
            transform = tf.translation_matrix(center)
            
            # Orient the cylinder
            z_axis = np.array([0, 0, 1])
            if not np.allclose(direction, z_axis):
                rotation_axis = np.cross(z_axis, direction)
                rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
                angle = np.arccos(np.dot(z_axis, direction))
                rotation = tf.rotation_matrix(angle, rotation_axis)
                transform = tf.concatenate_matrices(transform, rotation)
            
            self.vis[name].set_object(cylinder, material)
            self.vis[name].set_transform(transform)
    
    def add_coordinate_frame(self, name: str, position: np.ndarray,
                           orientation: Optional[np.ndarray] = None,
                           scale: float = 0.1):
        """Add a coordinate frame to the visualization."""
        if orientation is None:
            orientation = np.eye(3)
        
        # Create axes
        colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]  # RGB
        axes = ['x', 'y', 'z']
        
        for i, (color, axis) in enumerate(zip(colors, axes)):
            end = position + scale * orientation[:, i]
            self.add_line(f"{name}_{axis}", position, end, color,
                         width=0.005)
    
    def clear(self):
        """Clear the visualization."""
        self.vis.delete()
    
    def close(self):
        """Close the visualizer."""
        if hasattr(self.vis, "close"):
            self.vis.close()


class TrajectoryLogger:
    """Logger specifically for trajectory optimization."""
    
    def __init__(self, log_file: Optional[str] = None):
        self.logger = Logger("TrajectoryOptimization")
        self.log_file = log_file
        self.iteration_data = []
        
        if log_file:
            # Add file handler
            file_handler = logging.FileHandler(log_file)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            file_handler.setFormatter(formatter)
            self.logger.logger.addHandler(file_handler)
    
    def log_iteration(self, iteration: int, cost: float,
                     constraint_violation: float,
                     solver_time: float, **kwargs):
        """Log optimization iteration data."""
        data = {
            'iteration': iteration,
            'cost': cost,
            'constraint_violation': constraint_violation,
            'solver_time': solver_time,
            **kwargs
        }
        self.iteration_data.append(data)
        
        self.logger.info(
            f"Iteration {iteration}: cost={cost:.6f}, "
            f"constraint_violation={constraint_violation:.6f}, "
            f"time={solver_time:.3f}s"
        )
    
    def log_solution(self, success: bool, final_cost: float,
                    total_time: float, **kwargs):
        """Log final solution data."""
        status = "SUCCESS" if success else "FAILED"
        self.logger.info(
            f"Optimization {status}: final_cost={final_cost:.6f}, "
            f"total_time={total_time:.3f}s"
        )
        
        for key, value in kwargs.items():
            self.logger.info(f"{key}: {value}")
    
    def get_iteration_data(self) -> List[Dict[str, Any]]:
        """Get all logged iteration data."""
        return self.iteration_data
    
    def save_data(self, filename: str):
        """Save logged data to file."""
        import json
        with open(filename, 'w') as f:
            json.dump(self.iteration_data, f, indent=2)
        self.logger.info(f"Data saved to {filename}")


def create_simple_robot_urdf(n_joints: int = 5,
                           link_length: float = 0.2) -> str:
    """Create a simple URDF string for testing."""
    urdf = f"""<?xml version="1.0"?>
<robot name="simple_robot">
    <link name="base_link">
        <visual>
            <geometry>
                <box size="{link_length} 0.05 0.05"/>
            </geometry>
            <material name="blue">
                <color rgba="0 0 0.8 1"/>
            </material>
        </visual>
    </link>
"""
    
    for i in range(n_joints):
        urdf += f"""
    <link name="link_{i+1}">
        <visual>
            <geometry>
                <box size="{link_length} 0.05 0.05"/>
            </geometry>
            <material name="red">
                <color rgba="0.8 0 0 1"/>
            </material>
        </visual>
    </link>
    
    <joint name="joint_{i+1}" type="revolute">
        <parent link="link_{i}"/>
        <child link="link_{i+1}"/>
        <origin xyz="{link_length} 0 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-3.14" upper="3.14" effort="100" velocity="10"/>
    </joint>
"""
    
    urdf += """
</robot>
"""
    return urdf


def save_urdf_to_file(urdf_content: str, filename: str):
    """Save URDF content to file."""
    with open(filename, 'w') as f:
        f.write(urdf_content)


def load_robot_from_urdf(urdf_path: str, timestep: float = 0.05):
    """Load robot from URDF file."""
    from .robot import Robot
    return Robot(urdf_path=urdf_path, timestep=timestep) 