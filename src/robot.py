import time
import numpy as np
import casadi as ca
import pinocchio as pin
import pinocchio.casadi as cpin
from pinocchio.visualize import MeshcatVisualizer


class Robot:
    """Robot model class for trajectory optimization using Pinocchio CasADi."""
    FLOATING_VEL = 6
    FLOATING_POS = 7
    PLANAR_FLOATING_VEL = 3
    PLANAR_FLOATING_POS = 4

    def __init__(self, urdf_path, mesh_dir, planar=False, timestep=0.05, add_planar_floating_base=True):
        # Initialize Pinocchio model
        self.model, self.collision_model, self.visual_model = pin.buildModelsFromUrdf(urdf_path, mesh_dir)
        self.data = self.model.createData()

        # Meshcat visualization
        self.viz = MeshcatVisualizer(self.model, self.collision_model, self.visual_model)
        self.viz.initViewer(open=True)
        self.viz.loadViewerModel()

        print(f"grav: {self.model.gravity}")

        # Update robot parameters based on loaded model
        self.nq = self.model.nq
        self.nv = self.model.nv

        # Note that for now we are only working with Euler angles for floating base robots.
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

        # Create Pinocchio CasADi wrapper
        self.cmodel = cpin.Model(self.model)
        self.cdata = self.cmodel.createData()

        self.acc_func = None
        self.discrete_dynamics = None

        self.create_dynamics()

    def get_frame_id(self, frame: str) -> int:
        """Get the pinocchio frame id given the name of the frame."""
        return self.model.getFrameId(frame)

    def create_dynamics(self):
        """Create the acceleration expression and acceleration function."""
        nq = self.model.nq
        nv = self.model.nv

        q = ca.SX.sym("q", nq)
        v = ca.SX.sym("v", nv)
        u = ca.SX.sym("u", self.nj_act)
        # TODO: Add contact forces
        # F = ca.SX.sym("F", )

        B = np.concatenate((np.zeros((self.nv - self.nj_act, self.nj_act)), np.eye(self.nj_act)))
        print(f"[DYNAMICS] B shape: {B.shape}")
        tau =  B @ u
        a = cpin.aba(self.cmodel, self.cdata, q, v, tau)
        self.acc_func = ca.Function("acc", [q, v, u], [a], ["q", "v", "u"], ["a"])

        # Now make the discrete dynamics
        dt = ca.SX.sym("dt", 1)
        qkp1 = cpin.integrate(self.cmodel, q, v*dt)
        vkp1 = v + a*dt
        xkp1 = ca.vertcat(qkp1, vkp1)
        self.discrete_dynamics = ca.Function("disc_dyn", [q, v, u, dt], [xkp1], ["q", "v", "u", "dt"],
                                             ["xkp1"])


    
    def display_configuration(self, q):
        """Use meshcat to display a configuration."""
        self.viz.display(q)

    def display_trajectory(self, traj, dt):
        """Use meshcat to plot a trajectory on loop."""
        while True:
            for i in range(traj.shape[1]):
                q = traj[:self.nq, i]
                self.display_configuration(q)
                time.sleep(dt)