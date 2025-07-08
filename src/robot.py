import time
import threading

import numpy as np
import pinocchio as pin
import pinocchio.casadi as cpin
from pinocchio.visualize import MeshcatVisualizer
import subprocess
import os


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
                
                # Set default camera view to side angle
                self.set_side_view()
                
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

    def set_side_view(self, distance=3.0, height=1.0):
        """Set the camera to a side view angle.
        
        Args:
            distance: Distance from origin (default: 3.0)
            height: Height above ground (default: 1.0)
        """
        if self.viz is None:
            print("Visualizer not initialized. Call display_configuration first.")
            return
        
        try:
            # Access the meshcat viewer
            viewer = self.viz.viewer
            
            # Try using meshcat's camera control methods
            # For side view, we want camera at [0, distance, height] looking at [0, 0, 0]
            
            # Method 1: Try setting camera position and target
            try:
                # Set camera position and look-at target
                viewer["/Cameras/default/rotated/<object>"].set_property("position", [0, distance, height])
                viewer["/Cameras/default/rotated/<object>"].set_property("target", [0, 0, 0])
                print(f"Camera set using position/target method")
            except:
                # Method 2: Try using transform matrix with different orientation
                import numpy as np
                
                # Create transform matrix for side view
                # Camera at [0, distance, height] looking towards origin
                # This should give us a side view looking along the x-axis
                transform = np.array([
                    [0, -1, 0, 0],        # Rotate 90 degrees around z-axis (side view)
                    [1, 0, 0, -distance], # Move camera back along x-axis
                    [0, 0, 1, -height],   # Move camera down along z-axis
                    [0, 0, 0, 1]
                ])
                
                viewer["/Cameras/default/rotated/<object>"].set_transform(transform)
                print(f"Camera set using transform method")
            
            print(f"Camera positioned for side view: distance={distance}, height={height}")
            print("If still not correct, try manually adjusting in the browser:")
            print("- Right-click and drag to rotate")
            print("- Mouse wheel to zoom")
            print("- Middle-click and drag to pan")
            
        except Exception as e:
            print(f"Error setting camera view: {e}")
            print("Camera view not available. You can manually adjust in the browser.")

    def add_stair_box(self, position=[0.3, 0, 0.075], 
                      size=[0.4, 0.5, 0.15], 
                      color=[0.2, 0.8, 0.2, 0.8],
                      name="stair_box"):
        """Add a box representing a stair obstacle to the visualization.
        
        Args:
            position: [x, y, z] position of the box center
            size: [width, depth, height] dimensions of the box
            color: [r, g, b, a] color with alpha transparency
            name: Unique name for the box in the viewer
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
            
            # Try multiple material types to ensure visibility
            # First try MeshBasicMaterial which doesn't depend on lighting
            # color = [0.8, 0.1, 0.1, 0.9]  # Red with 90% opacity

          

            r, g_b, b = [int(255 * c) for c in color[:3]]  # Convert to 0–255
            rgb_int = (r << 16) + (g_b << 8) + b           # Encode to 24-bit int

            material = g.MeshBasicMaterial(
                color=rgb_int,
                transparent=True
            )


            
            # Create transform matrix
            transform = tf.translation_matrix(position)
            
            # Add to viewer with a unique name
            viewer[name].set_object(box, material)
            viewer[name].set_transform(transform)
            
            print(f"Added stair box '{name}' at position {position} with size {size}")
            print(f"Color: RGB={color[:3]}, Alpha={color[3]}")
            print("Using MeshBasicMaterial (lighting-independent)")
            
        except Exception as e:
            print(f"Error adding stair box: {e}")
            print("Stair visualization not available.")

    def add_three_stair_boxes(self, stair_height=0.15, stair_config=None):
        """Add three separate stair boxes to represent the stair steps.
        
        Args:
            stair_height: Height of each step (meters)
            stair_config: Optional dictionary containing stair configuration parameters
                         (step_x_positions, step_height, etc.)
        """
        # Use the same brown color for all stairs
        brown_color = [0.59, 0.29, 0.0, 0.9]  # Dark brown with 90% opacity
        
        # Get stair parameters from config if available
        if stair_config is not None:
            step_x_positions = stair_config.get('step_x_positions', [-0.15, 0.15])
            # step_height = stair_config.get('step_height', stair_height)
            step_height = stair_height
            print(f"Using stair config: step_x_positions={step_x_positions}, step_height={step_height}")
        else:
            # Default values for backward compatibility
            step_x_positions = [-0.15, 0.15]
            step_height = stair_height
            print(f"Using default stair parameters: step_x_positions={step_x_positions}, step_height={step_height}")
        
        # Calculate stair positions based on step_x_positions
        if len(step_x_positions) >= 2:
            x1, x2 = step_x_positions[0], step_x_positions[1]
            
            # Calculate stair box positions and sizes
            stair_width = abs(x2 - x1)  # Width of each stair step
            
            # First stair (before first step transition)
            first_stair_center_x = x1 - stair_width/2
      
            first_stair_height = 0.0 - step_height*1.5
            self.add_stair_box(
                position=[first_stair_center_x, 0.15, first_stair_height],
                size=[stair_width, 0.5, abs(step_height)],
                color=brown_color,
                name="stair_box_1"
            )
            
            # Second stair (between step transitions)
            second_stair_center_x = (x1 + x2) / 2
            second_stair_height = 0.0 - step_height/2
            self.add_stair_box(
                position=[second_stair_center_x, 0.15, second_stair_height],
                size=[stair_width, 0.5, abs(step_height)],
                color=brown_color,
                name="stair_box_2"
            )
            
            # Third stair (after second step transition)
            third_stair_center_x = x2 + stair_width/2
            third_stair_height = 0.0 + step_height/2
            self.add_stair_box(
                position=[third_stair_center_x, 0.15, third_stair_height],
                size=[stair_width, 0.5, abs(step_height)],
                color=brown_color,
                name="stair_box_3"
            )
        else:
            # Fallback to original hardcoded positions
            print("Warning: Using fallback stair positions")
            
            # Ground level stair (bottom at z=0)
            first_stair_center_z = abs(step_height)/2.0
            # First step level stair (bottom at step_height)
            second_stair_center_z = abs(step_height) + abs(step_height)/2.0
            # Second step level stair (bottom at 2*step_height)
            third_stair_center_z = 2*abs(step_height) + abs(step_height)/2.0
            
            self.add_stair_box(
                position=[-0.3, 0, first_stair_center_z],
                size=[0.3, 0.5, abs(step_height)],
                color=brown_color,
                name="stair_box_1"
            )
            
            self.add_stair_box(
                position=[0.0, 0, second_stair_center_z],
                size=[0.3, 0.5, abs(step_height)],
                color=brown_color,
                name="stair_box_2"
            )
            
            self.add_stair_box(
                position=[0.3, 0, third_stair_center_z],
                size=[0.3, 0.5, abs(step_height)],
                color=brown_color,
                name="stair_box_3"
            )
        
        print(f"Added three stair boxes with height {step_height}m")

    

    def display_trajectory(self, traj, dt):
        """Use meshcat to plot a trajectory on loop."""
        stop_event = threading.Event()

        # Thread that waits for Enter key
        def wait_for_enter():
            input("Press Enter to stop visualization...\n")
            stop_event.set()

        # Start the input listener thread
        listener_thread = threading.Thread(target=wait_for_enter)
        listener_thread.daemon = True
        listener_thread.start()

        try:
            while not stop_event.is_set():
                for i in range(traj.shape[1]):
                    if stop_event.is_set():
                        break
                    q = traj[:self.nq, i]
                    self.display_configuration(q)
                    time.sleep(dt)
        except Exception as e:
            print(f"Error during trajectory visualization: {e}")
        finally:
            print("Visualization stopped.")

        # try:
        #     while True:
        #         for i in range(traj.shape[1]):
        #             q = traj[:self.nq, i]
        #             self.display_configuration(q)
        #             time.sleep(dt)
        # except KeyboardInterrupt:
        #     print("\nTrajectory visualization stopped by user.")
        # except Exception as e:
        #     print(f"Error during trajectory visualization: {e}")
        #     print("Stopping visualization.")

    def save_trajectory_animation(self, traj, dt, filename="trajectory_animation.mp4", fps=None):
        """Save trajectory animation to a video file.
        
        Args:
            traj: Trajectory data (nq x num_nodes)
            dt: Time step between frames
            filename: Output video filename
            fps: Frames per second for the video. If None, automatically calculated 
                 to match trajectory duration (1 second video = 1 second trajectory)
        """
        if self.viz is None:
            print("Visualizer not initialized. Call display_configuration first.")
            return
        
        try:
            # Calculate trajectory duration
            trajectory_duration = (traj.shape[1] - 1) * dt
            
            # Auto-calculate FPS if not provided
            if fps is None:
                # Make 1 second of video = 1 second of trajectory
                fps = traj.shape[1] - 1  # Number of frames = number of time steps
                print(f"Auto-calculated FPS: {fps} (trajectory duration: {trajectory_duration:.2f}s)")
            else:
                print(f"Using specified FPS: {fps}")
            
            print(f"Recording trajectory animation to {filename}...")
            print(f"Trajectory duration: {trajectory_duration:.2f}s, Video duration: {trajectory_duration:.2f}s")
            
            # Use ffmpeg to record the meshcat window
            self._record_with_ffmpeg(traj, dt, filename, fps)
            
        except Exception as e:
            print(f"Error during animation: {e}")
            print("Animation recording not available.")

    def _record_with_ffmpeg(self, traj, dt, filename, fps):
        """Record the meshcat window using ffmpeg."""
        try:
            # Check if ffmpeg is available
            subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("ffmpeg not found. Please install ffmpeg first:")
            print("  Ubuntu/Debian: sudo apt install ffmpeg")
            print("  macOS: brew install ffmpeg")
            print("  Windows: Download from https://ffmpeg.org/download.html")
            return
        
        # Get display info for X11
        display = os.environ.get('DISPLAY', ':0')
        
        # Find the meshcat window (usually contains "meshcat" in the title)
        try:
            # Get window info using xwininfo
            result = subprocess.run(
                ["xwininfo", "-name", "meshcat"], 
                capture_output=True, text=True, check=True
            )
            
            # Parse window geometry
            lines = result.stdout.split('\n')
            geometry = {}
            for line in lines:
                if 'Absolute upper-left X:' in line:
                    geometry['x'] = int(line.split(':')[1].strip())
                elif 'Absolute upper-left Y:' in line:
                    geometry['y'] = int(line.split(':')[1].strip())
                elif 'Width:' in line:
                    geometry['width'] = int(line.split(':')[1].strip())
                elif 'Height:' in line:
                    geometry['height'] = int(line.split(':')[1].strip())
            
            if not all(k in geometry for k in ['x', 'y', 'width', 'height']):
                raise ValueError("Could not parse window geometry")
                
        except (subprocess.CalledProcessError, ValueError) as e:
            print(f"Could not find meshcat window: {e}")
            print("Please make sure the meshcat browser window is open and visible")
            return
        
        print(f"Found meshcat window at {geometry['x']},{geometry['y']} "
              f"({geometry['width']}x{geometry['height']})")
        
        # Start ffmpeg recording
        ffmpeg_cmd = [
            "ffmpeg",
            "-f", "x11grab",
            "-s", f"{geometry['width']}x{geometry['height']}",
            "-i", f"{display}+{geometry['x']},{geometry['y']}",
            "-framerate", str(fps),
            "-y",  # Overwrite output file
            filename
        ]
        
        print("Starting ffmpeg recording...")
        print(f"Command: {' '.join(ffmpeg_cmd)}")
        
        # Start ffmpeg process
        ffmpeg_process = subprocess.Popen(ffmpeg_cmd)
        
        # Wait a moment for ffmpeg to start
        time.sleep(1)
        
        # Play the trajectory
        print("Playing trajectory...")
        for i in range(traj.shape[1]):
            q = traj[:self.nq, i]
            self.display_configuration(q)
            time.sleep(dt)
        
        # Stop recording
        print("Stopping recording...")
        ffmpeg_process.terminate()
        ffmpeg_process.wait()
        
        print(f"Animation saved to {filename}")
        
    def _record_with_ffmpeg_alternative(self, traj, dt, filename, fps):
        """Alternative ffmpeg method using screen recording."""
        try:
            # Check if ffmpeg is available
            subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("ffmpeg not found. Please install ffmpeg first.")
            return
        
        print("Starting screen recording with ffmpeg...")
        print("Please make sure the meshcat window is visible and focused")
        
        # Use a simpler approach - record the entire screen
        ffmpeg_cmd = [
            "ffmpeg",
            "-f", "x11grab",
            "-s", "1920x1080",  # Common resolution, adjust as needed
            "-i", ":0.0",
            "-framerate", str(fps),
            "-y",
            filename
        ]
        
        ffmpeg_process = subprocess.Popen(ffmpeg_cmd)
        time.sleep(1)
        
        # Play the trajectory
        print("Playing trajectory...")
        for i in range(traj.shape[1]):
            q = traj[:self.nq, i]
            self.display_configuration(q)
            time.sleep(dt)
        
        ffmpeg_process.terminate()
        ffmpeg_process.wait()
        
        print(f"Animation saved to {filename}")

    def end_effector_pose(self, q, frame_name):
        """
        Get the pose of an end effector frame.
        """
        frame_id = self.model.getFrameId(frame_name)
        pin.forwardKinematics(self.model, self.data, q)
        return self.data.oMf[frame_id].translation, self.data.oMf[frame_id].rotation