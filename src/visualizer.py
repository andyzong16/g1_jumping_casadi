import numpy as np
import meshcat
import meshcat.geometry as g
import meshcat.transformations as tf


class RobotVisualizer:
    """3D robot visualizer using Meshcat."""
    
    def __init__(self):
        self.vis = meshcat.Visualizer()
        self.vis.open()
        
    def visualize_robot(self, robot, q, color=(0.8, 0.8, 0.8)):
        """Visualize the robot in a given configuration."""
        # Clear previous visualization
        self.vis.delete()
        
        # Create robot links
        for i in range(robot.nq):
            # Create a simple box for each link
            link_length = 0.2
            link = g.Box([link_length, 0.05, 0.05])
            material = g.MeshLambertMaterial(color=color)
            
            # Position the link
            transform = tf.translation_matrix([i * link_length, 0, 0])
            self.vis[f"link_{i}"].set_object(link, material)
            self.vis[f"link_{i}"].set_transform(transform)
            
    def visualize_trajectory(self, robot, q_traj, dt=0.01):
        """Visualize a trajectory."""
        for i, q in enumerate(q_traj.T):
            self.visualize_robot(robot, q)
            import time
            time.sleep(dt)
            
    def close(self):
        """Close the visualizer."""
        self.vis.close() 