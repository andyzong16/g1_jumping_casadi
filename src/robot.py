import numpy as np
import casadi as ca
import pinocchio as pin
from .pinocchio_casadi import PinocchioCasadi

class Robot:
    """Robot model class for trajectory optimization using Pinocchio CasADi."""
    
    def __init__(self, urdf_path=None, timestep=0.05, add_planar_floating_base=True):
        # Initialize Pinocchio model
        if urdf_path is None:
            # Create a simple 5-DOF robot model
            self.model = self._create_simple_model()
        else:
            # Load model from URDF
            self.model = pin.buildModelFromUrdf(urdf_path)
            
            # Add planar floating base if requested
            if add_planar_floating_base:
                self.model = self._add_planar_floating_base(self.model)
        
        # Update robot parameters based on loaded model
        self.nq = self.model.nq
        self.nv = self.model.nv
        
        # Calculate number of actuated joints
        # The URDF already contains the planar floating base joint
        # So we need to count the actual actuated joints from the model
        # For the Rabbit model: 4 actuated joints (LeftHip, LeftKnee, RightHip, RightKnee)
        # The planar_base joint is unactuated
        if add_planar_floating_base:
            # Count actuated joints by looking at joint types
            # Planar joints are unactuated, revolute joints are actuated
            self.nj_act = 0
            for joint_id in range(1, self.model.njoints):  # Skip universe joint
                joint = self.model.joints[joint_id]
                if hasattr(joint, 'shortname'):
                    shortname = joint.shortname()
                    if shortname in ['JointModelRX', 'JointModelRY', 'JointModelRZ']:
                        self.nj_act += 1
        else:
            # Same logic - count actuated joints
            self.nj_act = 0
            for joint_id in range(1, self.model.njoints):  # Skip universe joint
                joint = self.model.joints[joint_id]
                if hasattr(joint, 'shortname'):
                    shortname = joint.shortname()
                    if shortname in ['JointModelRX', 'JointModelRY', 'JointModelRZ']:
                        self.nj_act += 1
        
        # Get joint limits from model
        self.joint_bounds_lower = np.array([-np.pi/2] * self.nj_act)
        self.joint_bounds_upper = np.array([np.pi/2] * self.nj_act)
        self.joint_vel_bounds = np.array([10.0] * self.nj_act)
        
        # Torque limits
        self.torque_lims = np.array([100.0] * self.nj_act)
        
        # Link lengths (default values, can be updated based on model)
        self.thigh_length = 0.3
        self.calf_length = 0.3
        
        # Foot parameters
        self.foot_r = np.array([0.0, 0.0])  # Foot radius
        
        # Swing leg parameters
        self.swing = 3  # Index of swing leg
        
        # Create Pinocchio CasADi wrapper
        self.pinocchio_casadi = PinocchioCasadi(self.model, timestep=timestep, 
                                               nj_act=self.nj_act)
        
    def _add_planar_floating_base(self, model):
        """Add planar floating base to the model."""
        # For now, just return the original model
        # The URDF should already have the floating base defined
        return model
        
    def _create_simple_model(self):
        """Create a simple 5-DOF robot model for testing."""
        model = pin.Model()
        
        # Add joints (assuming a simple chain)
        joint_placement = pin.SE3.Identity()
        
        # Add 5 revolute joints
        for i in range(5):
            joint_placement = joint_placement * pin.SE3.Random()
            model.addJoint(i, pin.JointModelRZ(), joint_placement, f"joint_{i}")
            
        # Add a dummy body at the end
        model.appendBodyToJoint(4, pin.Inertia.Random(), pin.SE3.Identity())
        
        return model
        
    def forward_kinematics(self, q, link_idx, offset=np.zeros(3)):
        """Compute forward kinematics for a given link using Pinocchio CasADi."""
        if isinstance(q, ca.SX) or isinstance(q, ca.MX):
            # Use CasADi function from PinocchioCasadi
            fk_result = self.pinocchio_casadi.get_forward_kinematics(q, link_idx)
            return fk_result.translation + offset
        else:
            # For numpy, use Pinocchio directly
            pin.computeForwardKinematics(self.model, self.pinocchio_casadi.cdata, q)
            if link_idx < len(self.model.frames):
                frame_id = link_idx
                frame_placement = self.pinocchio_casadi.cdata.oMf[frame_id]
                return frame_placement.translation + offset
            else:
                return np.zeros(3)
        
    def jacobian(self, q, link_idx, offset=np.zeros(3)):
        """Compute the geometric Jacobian for a given link using Pinocchio CasADi."""
        if isinstance(q, ca.SX) or isinstance(q, ca.MX):
            # Use CasADi function from PinocchioCasadi
            return self.pinocchio_casadi.get_jacobian(q, link_idx)
        else:
            # For numpy, use Pinocchio
            pin.computeJointJacobians(self.model, self.pinocchio_casadi.cdata, q)
            if link_idx < len(self.model.frames):
                frame_id = link_idx
                pin.updateFramePlacements(self.model, self.pinocchio_casadi.cdata)
                J = pin.computeFrameJacobian(self.model, self.pinocchio_casadi.cdata, 
                                           q, frame_id, pin.ReferenceFrame.WORLD)
                return J
            else:
                return np.zeros((6, self.nq))
        
    def mass_matrix(self, q):
        """Compute the mass matrix using Pinocchio CasADi."""
        if isinstance(q, ca.SX) or isinstance(q, ca.MX):
            # Use CasADi function from PinocchioCasadi
            return self.pinocchio_casadi.get_mass_matrix(q)
        else:
            # For numpy, use Pinocchio
            return pin.crba(self.model, self.pinocchio_casadi.cdata, q)
        
    def coriolis_matrix(self, q, v):
        """Compute the Coriolis matrix using Pinocchio CasADi."""
        if isinstance(q, ca.SX) or isinstance(q, ca.MX):
            # Use CasADi function from PinocchioCasadi
            return self.pinocchio_casadi.get_coriolis_matrix(q, v)
        else:
            # For numpy, use Pinocchio
            return pin.computeCoriolisMatrix(self.model, self.pinocchio_casadi.cdata, q, v)
        
    def gravity_vector(self, q):
        """Compute the gravity vector using Pinocchio CasADi."""
        if isinstance(q, ca.SX) or isinstance(q, ca.MX):
            # Use CasADi function from PinocchioCasadi
            return self.pinocchio_casadi.get_gravity_vector(q)
        else:
            # For numpy, use Pinocchio
            return pin.computeGeneralizedGravity(self.model, self.pinocchio_casadi.cdata, q)
            
    def forward_dynamics(self, x, u):
        """Compute forward dynamics using Pinocchio CasADi."""
        return self.pinocchio_casadi.forward(x, u) 