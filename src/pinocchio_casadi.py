import numpy as np
import casadi as ca
import pinocchio as pin
import pinocchio.casadi as cpin


class PinocchioCasadi:
    """Take a Pinocchio model, turn it into a CasADi model and define the appropriate graphs."""

    def __init__(self, model: pin.Model, timestep=0.05, nj_act=None):
        self.model = model
        self.cmodel = cpin.Model(model)  # cast to CasADi model
        self.cdata = self.cmodel.createData()
        self.timestep = timestep
        self.nj_act = nj_act if nj_act is not None else model.nv
        self.create_dynamics()
        self.create_discrete_dynamics()

    def create_dynamics(self):
        """Create the acceleration expression and acceleration function."""
        nq = self.model.nq
        nv = self.model.nv
        nu = self.nj_act  # Use number of actuated joints
        
        q = ca.SX.sym("q", nq)
        v = ca.SX.sym("v", nv)
        u = ca.SX.sym("u", nu)  # Control input for actuated joints only
        
        self.u_node = u
        self.q_node = q
        self.v_node = v

        # For underactuated systems, create a selection matrix
        # S maps actuated torques to full torque vector: tau = S * u
        # For planar floating base: tau = [0, 0, 0, u1, u2, u3, u4]
        S = ca.SX.zeros(nv, nu)
        S[nv-nu:, :] = ca.SX.eye(nu)  # Last nu rows are identity
        
        # Use ABA with the mapped torques
        tau = S @ u
        a = cpin.aba(self.cmodel, self.cdata, q, v, tau)
        
        self.acc = a
        self.acc_func = ca.Function("acc", [q, v, u], [a], ["q", "v", "u"], ["a"])

    def create_discrete_dynamics(self):
        """Create the map `(q,v) -> (qnext, vnext)` using semi-implicit Euler integration."""
        q = self.q_node
        v = self.v_node
        u = self.u_node
        
        # Get acceleration from the acceleration function
        a = self.acc_func(q, v, u)
        
        dt = self.timestep
        vnext = v + a * dt
        
        # For configuration integration, use Pinocchio's integrate function
        # This is the proper way to handle floating base systems
        qnext = cpin.integrate(self.cmodel, q, vnext * dt)

        self.dyn_qv_fn_ = ca.Function(
            "discrete_dyn",
            [q, v, u],
            [qnext, vnext],
            ["q", "v", "u"],
            ["qnext", "vnext"],
        )

    def forward(self, x, u):
        """Forward simulation step."""
        nq = self.model.nq
        nv = self.model.nv
        q = x[:nq]
        v = x[nq:]
        qnext, vnext = self.dyn_qv_fn_(q, v, u)
        xnext = np.concatenate((qnext, vnext))
        return xnext

    def get_mass_matrix(self, q):
        """Get the mass matrix."""
        return cpin.crba(self.cmodel, self.cdata, q)

    def get_coriolis_matrix(self, q, v):
        """Get the Coriolis matrix."""
        return cpin.computeCoriolisMatrix(self.cmodel, self.cdata, q, v)

    def get_gravity_vector(self, q):
        """Get the gravity vector."""
        return cpin.computeGeneralizedGravity(self.cmodel, self.cdata, q)

    def get_jacobian(self, q, frame_id):
        """Get the geometric Jacobian for a frame."""
        return cpin.computeFrameJacobian(self.cmodel, self.cdata, q, frame_id, 
                                       pin.ReferenceFrame.WORLD)

    def get_forward_kinematics(self, q, frame_id):
        """Get the forward kinematics for a frame."""
        return cpin.updateFramePlacements(self.cmodel, self.cdata, q)[frame_id]


class SimpleRobotCasadi(PinocchioCasadi):
    """Simple 5-DOF robot using Pinocchio CasADi."""
    
    def __init__(self, timestep=0.05):
        model = self._create_simple_model()
        super().__init__(model=model, timestep=timestep)
        
    def _create_simple_model(self):
        """Create a simple 5-DOF robot model."""
        model = pin.Model()
        
        # Add joints (simple chain)
        joint_placement = pin.SE3.Identity()
        
        # Add 5 revolute joints
        for i in range(5):
            joint_placement = joint_placement * pin.SE3.Random()
            model.addJoint(i, pin.JointModelRZ(), joint_placement, f"joint_{i}")
            
        # Add a dummy body at the end
        model.appendBodyToJoint(4, pin.Inertia.Random(), pin.SE3.Identity())
        
        return model 