import time
import numpy as np
import pinocchio as pin
import pinocchio.casadi as cpin
from pinocchio.visualize import MeshcatVisualizer


class Robot:
    """Robot model class for trajectory optimization using Pinocchio CasADi."""
    FLOATING_VEL = 6
    FLOATING_POS = 7
    PLANAR_FLOATING_VEL = 3
    PLANAR_FLOATING_POS = 4

    def __init__(self, urdf_path, mesh_dir, planar=False):
        # Initialize Pinocchio model
        if planar:
            self.model, self.collision_model, self.visual_model = (
                pin.buildModelsFromUrdf(urdf_path, mesh_dir)
            )
        else:
            self.model, self.collision_model, self.visual_model = (
                pin.buildModelsFromUrdf(urdf_path, mesh_dir,
                                       pin.JointModelFreeFlyer())
            )
        self.data = self.model.createData()

        self.viz = None

        print(f"grav: {self.model.gravity}")

        # Update robot parameters based on loaded model
        self.nq = self.model.nq
        self.nv = self.model.nv

        # Note that for now we are only working with Euler angles for 
        # floating base robots.
        self.planar = planar

        # Calculate number of actuated joints
        if self.planar:
            self.nj_act = self.nv - self.PLANAR_FLOATING_VEL
        else:
            self.nj_act = self.nv - self.FLOATING_VEL
        
        # Get joint limits from model
        self.joint_bounds_lower = self.model.lowerPositionLimit
        self.joint_bounds_upper = self.model.upperPositionLimit
        self.joint_vel_bounds = np.array([10.0] * self.nv)
        
        # Torque limits
        self.torque_lims = self.model.effortLimit

        # Mass
        self._mass = pin.computeTotalMass(self.model)

        # Create Pinocchio CasADi wrapper
        self.cmodel = cpin.Model(self.model)
        self.cdata = self.cmodel.createData()

        self.acc_func = None
        self.discrete_dynamics = None

    @property
    def mass(self):
        return self._mass

    def get_frame_id(self, frame: str) -> int:
        """Get the pinocchio frame id given the name of the frame."""
        frame_id = self.model.getFrameId(frame)

        if frame_id == len(self.model.frames):
            raise RuntimeError(f"Frame {frame} not found in model!")

        return frame_id

    def display_configuration(self, q):
        """Use meshcat to display a configuration."""
        if self.viz is None:
            try:
                # Try to create visualizer with error handling
                self.viz = MeshcatVisualizer(
                    self.model, self.collision_model, self.visual_model
                )
                
                # Use default settings that work well with SSH port forwarding
                print("Starting meshcat viewer...")
                # This should work with port forwarding
                self.viz.initViewer(open=True)
                self.viz.loadViewerModel()
                print("Meshcat started successfully!")
                print("If using SSH, make sure to forward port 7000 to your "
                      "local machine")
                print("Then open http://localhost:7000 in your browser")
                    
            except Exception as e:
                print(f"Error creating meshcat visualizer: {e}")
                print("Skipping visualization.")
                return
        
        try:
            self.viz.display(q)
        except Exception as e:
            print(f"Error displaying configuration: {e}")
            print("Skipping visualization.")

    def add_stair_box(self, position=[0.3, 0, 0.075], 
                      size=[0.4, 0.5, 0.15], 
                      color=[0.8, 0.6, 0.4, 0.8]):
        """Add a box representing a stair obstacle to the visualization.
        
        Args:
            position: [x, y, z] position of the box center
            size: [width, depth, height] dimensions of the box
            color: [r, g, b, a] color with alpha transparency
        """
        if self.viz is None:
            print("Visualizer not initialized. Call display_configuration "
                  "first.")
            return
        
        try:
            # Access the meshcat viewer directly
            viewer = self.viz.viewer
            
            # Create box geometry
            import meshcat.geometry as g
            import meshcat.transformations as tf
            
            # Create box mesh
            box = g.Box(size)
            
            # Create material with color
            material = g.MeshLambertMaterial(
                color=color[:3], transparent=True, opacity=color[3]
            )
            
            # Create transform matrix
            transform = tf.translation_matrix(position)
            
            # Add to viewer
            viewer["stair_box"].set_object(box, material)
            viewer["stair_box"].set_transform(transform)
            
            print(f"Added stair box at position {position} with size {size}")
            
        except Exception as e:
            print(f"Error adding stair box: {e}")
            print("Stair visualization not available.")

    def display_trajectory(self, traj, dt):
        """Use meshcat to plot a trajectory on loop."""
        try:
            while True:
                for i in range(traj.shape[1]):
                    q = traj[:self.nq, i]
                    self.display_configuration(q)
                    time.sleep(dt)
        except KeyboardInterrupt:
            print("\nTrajectory visualization stopped by user.")
        except Exception as e:
            print(f"Error during trajectory visualization: {e}")
            print("Stopping visualization.")