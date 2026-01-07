import numpy as np
import casadi as ca
import pinocchio as pin
from typing import Dict, List, Optional
from abc import abstractmethod
from src.constraints.base import AuxiliaryConstraint
from src.robot import Robot
from src.constraints.state.holonomic import matrix_to_rpy_symbolic
from src.utils.math import angular_velocity_to_euler_rate_symbolic


class VirtualConstraintBase(AuxiliaryConstraint):
    """
    Abstract base class for virtual constraints using Bezier polynomials.
    
    This constraint adds Bezier polynomial coefficients as auxiliary decision 
    variables and enforces equality constraints that ensure:
    - bezier(time/total_time) = target_value (position tracking)
    - derivative(time/total_time) = target_velocity (velocity tracking)
    """
    
    def __init__(self, name: str, robot: Robot, index_key: Dict,
                 bezier_degree: int = 5,
                 enforce_velocity: bool = True,
                 parameters: Optional[Dict] = None):
        """
        Initialize Bezier virtual constraint base.
        
        Args:
            name: Constraint name
            robot: Robot object
            index_key: Variable index dictionary
            bezier_degree: Degree of Bezier polynomials
            enforce_velocity: Whether to enforce velocity constraints
            parameters: Additional parameters
        """
        self.robot = robot
        self.bezier_degree = bezier_degree
        self.enforce_velocity = enforce_velocity
        
        # Set up bounds for equality constraints 
        # (zero for position and velocity tracking)
        if enforce_velocity:
            # Position and velocity constraints
            constraint_size = 2 * self.n_constraints
            
        else:
            # Only position constraints
            constraint_size = self.n_constraints
            
        lb = np.zeros(constraint_size)
        ub = np.zeros(constraint_size)

        is_equality = True
        if self.enforce_velocity:
            lb[self.n_constraints:] = -0.03
            ub[self.n_constraints:] = 0.03
            is_equality = False

        
        
        super().__init__(
            name=name,
            is_equality=is_equality,
            lb=lb,
            ub=ub,
            index_key=index_key,
            parameters=parameters or {}
        )
        
        # Build CasADi functions for Bezier evaluation
        self._build_bezier_functions()
    
    @property
    @abstractmethod
    def n_constraints(self) -> int:
        """Number of constraints to enforce."""
        pass
    
    @property
    @abstractmethod
    def n_coefficients(self) -> int:
        """Number of Bezier coefficients needed."""
        pass
    
    def _build_bezier_functions(self):
        """Build CasADi functions for Bezier polynomial evaluation."""
        # Symbolic variables
        t = ca.SX.sym("t", 1)  # Normalized time [0, 1]
        coeffs = ca.SX.sym("coeffs", self.bezier_degree + 1)  # Bezier coeffs
        
        # Build Bernstein polynomials
        def bernstein_poly(t, i, n):
            """Compute Bernstein polynomial B_i^n(t)."""
            if i < 0 or i > n:
                return 0.0
            # Compute binomial coefficient manually: C(n,i) = n!/(i!(n-i)!)
            # For small n, we can precompute the coefficients
            if n <= 10:  # Handle common cases
                binomial_coeffs = {
                    1: [1, 1],
                    2: [1, 2, 1],
                    3: [1, 3, 3, 1],
                    4: [1, 4, 6, 4, 1],
                    5: [1, 5, 10, 10, 5, 1],
                    6: [1, 6, 15, 20, 15, 6, 1],
                    7: [1, 7, 21, 35, 35, 21, 7, 1],
                    8: [1, 8, 28, 56, 70, 56, 28, 8, 1],
                    9: [1, 9, 36, 84, 126, 126, 84, 36, 9, 1],
                    10: [1, 10, 45, 120, 210, 252, 210, 120, 45, 10, 1]
                }
                if n in binomial_coeffs and i < len(binomial_coeffs[n]):
                    coeff = binomial_coeffs[n][i]
                else:
                    coeff = 1.0  # Fallback
            else:
                # For larger n, use a simple approximation or compute manually
                coeff = 1.0  # Fallback for now
            
            return coeff * (t ** i) * ((1 - t) ** (n - i))
        
        # Evaluate Bezier curve
        bezier_val = 0.0
        for i in range(self.bezier_degree + 1):
            bezier_val += coeffs[i] * bernstein_poly(t, i, self.bezier_degree)
        
        # Use CasADi's automatic differentiation for the derivative
        bezier_deriv = ca.gradient(bezier_val, t)
        
        # Create CasADi functions
        self.bezier_function = ca.Function(
            "bezier", [t, coeffs], [bezier_val], ["t", "coeffs"], ["value"]
        )
        self.bezier_derivative_function = ca.Function(
            "bezier_deriv", [t, coeffs], [bezier_deriv], 
            ["t", "coeffs"], ["derivative"]
        )
    
    def coeffs_for_constraint(self, j, S):
        """Return the (bezier_degree+1)-vector for constraint j."""
        start_idx, end_idx = self.index_key["bezier_coeffs"]
        step = self.bezier_degree + 1  # 6 if degree = 5
        start = j * step + start_idx
        return S[start:start + step]  # contiguous slice
    
    @abstractmethod
    def get_target_values(self, x, u, S, node_idx):
        """Get target values for position and velocity constraints."""
        pass
    
    def constraint_function(self, x, u, S, node_idx, *args):
        """Evaluate the virtual constraint function."""
        total_nodes = int(self.parameters.get("nodes", 1))
        
        # Get target values from subclass
        q_target, v_target = self.get_target_values(x, u, S, node_idx, *args)
        
        t_norm = 0.0 if total_nodes == 1 else node_idx / (total_nodes - 1)

        g = []
        for i in range(self.n_constraints):
            bez = self.bezier_function(
                t_norm, self.coeffs_for_constraint(i, S)
            )
            g.append(q_target[i] - bez)

        if self.enforce_velocity:
            T = S[self.index_key["T"][0]]  # scalar
            for i in range(self.n_constraints):
                dbez = self.bezier_derivative_function(
                    t_norm, self.coeffs_for_constraint(i, S)
                )
                vel_err = v_target[i] - dbez / ca.fmax(T, 1e-8)
                g.append(vel_err*0.0001)

        return ca.vertcat(*g)
    
    def get_initial_guess_for_coefficients(
        self,
        initial_trajectory: np.ndarray,
        times: np.ndarray
    ) -> np.ndarray:
        """
        Generate initial guess for Bezier coefficients from trajectory data.
        
        Args:
            initial_trajectory: Initial trajectory data 
                [n_constraints, n_points]
            times: Time points [n_points]
            
        Returns:
            Initial guess for Bezier coefficients [n_constraints, degree+1]
        """
        coeffs_guess = np.zeros((self.n_constraints, self.bezier_degree + 1))
        
        for i in range(self.n_constraints):
            if initial_trajectory.shape[1] > 0:
                mid_idx = initial_trajectory.shape[1] // 2
                mid_value = initial_trajectory[i, mid_idx]
            else:
                mid_value = 0.0
            
            # Set all coefficients to the same value for a constant trajectory
            coeffs_guess[i, :] = mid_value
        
        return coeffs_guess.flatten()


class JointVirtualConstraint(VirtualConstraintBase):
    """
    Virtual constraint using Bezier polynomials for joint trajectory tracking.
    
    This constraint adds Bezier polynomial coefficients as auxiliary decision 
    variables and enforces equality constraints that ensure:
    - bezier(time/total_time) = q (position tracking)
    - derivative(time/total_time) = dq (velocity tracking)
    
    Can be used for joint-level virtual constraints.
    """
    
    def __init__(self, name: str, robot: Robot, index_key: Dict,
                 target_joints: List[int],
                 bezier_degree: int = 5,
                 enforce_velocity: bool = True,
                 parameters: Optional[Dict] = None):
        """
        Initialize Bezier virtual constraint.
        
        Args:
            name: Constraint name
            robot: Robot object
            index_key: Variable index dictionary
            target_joints: List of joint indices to constrain
            bezier_degree: Degree of Bezier polynomials
            enforce_velocity: Whether to enforce velocity constraints
            parameters: Additional parameters
        """
        self.target_joints = target_joints
        self._n_constraints = len(target_joints)
        self._n_coefficients = self._n_constraints * (bezier_degree + 1)
        
        super().__init__(
            name=name,
            robot=robot,
            index_key=index_key,
            bezier_degree=bezier_degree,
            enforce_velocity=enforce_velocity,
            parameters=parameters
        )
    
    @property
    def n_constraints(self) -> int:
        """Number of joint constraints to enforce."""
        return self._n_constraints
    
    @property
    def n_coefficients(self) -> int:
        """Number of Bezier coefficients needed."""
        return self._n_coefficients
    
    def get_target_values(self, x, u, S, node_idx):
        """Get target joint positions and velocities."""
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        v = x[self.index_key["v"][0]:self.index_key["v"][1]]

        q_target = q[self.robot.FLOATING_POS + ca.DM(self.target_joints)]
        v_target = v[self.robot.FLOATING_VEL + ca.DM(self.target_joints)]
        
        return q_target, v_target


class MixedVirtualConstraint(VirtualConstraintBase):
    """
    Virtual constraint using Bezier polynomials for mixed trajectory tracking.
    
    This constraint can handle a mix of:
    - Joint positions
    - End effector positions
    - End effector orientations
    
    Each constraint type uses Bezier polynomials for trajectory generation.
    """
    
    def __init__(self, name: str, robot: Robot, index_key: Dict,
                 constraint_specs: List[Dict],
                 bezier_degree: int = 5,
                 enforce_velocity: bool = True,
                 reference_frame_type: str = "global",
                 frame: str = "origin",
                 frame_domain: str = None,
                 current_domain_name: str = None,
                 parameters: Optional[Dict] = None):
        """
        Initialize mixed virtual constraint.

        Args:
            name: Constraint name
            robot: Robot object
            index_key: Variable index dictionary
            constraint_specs: List of constraint specifications. Each spec is a
                             dict:
                - For joints: {"type": "joint", "indices": [0, 1, 2]}
                - For end effector position: {"type": "ee_pos",
                  "frame": "ee_link", "axes": [0, 1, 2]}
                - For end effector orientation: {"type": "ee_ori",
                  "frame": "ee_link", "axes": [0, 1, 2]}
            stance_foot_frame: Frame name to use as stance foot reference
            bezier_degree: Degree of Bezier polynomials
            enforce_velocity: Whether to enforce velocity constraints
            reference_frame_type: "global" or "body"
            frame: Frame name to use as reference
            frame_domain: Domain name that the frame belongs to (e.g., "single_support", "flight_phase")
            current_domain_name: Name of the domain this constraint belongs to
            parameters: Additional parameters
        """
        self.constraint_specs = constraint_specs

        self._n_constraints = self._calculate_total_constraints()
        self._n_coefficients = self._n_constraints * (bezier_degree + 1)

        super().__init__(
            name=name,
            robot=robot,
            index_key=index_key,
            bezier_degree=bezier_degree,
            enforce_velocity=enforce_velocity,
            parameters=parameters
        )

        if frame_domain is None:
            raise ValueError(f"frame_domain must be specified for constraint '{name}'")

        if current_domain_name is None:
            raise ValueError(f"current_domain_name must be specified for constraint '{name}'")

        self.ref_frame_type = reference_frame_type
        self.frame = frame
        self.frame_domain = frame_domain
        self.current_domain_name = current_domain_name
        self.prev_domain_frame_pos = np.zeros(3)
        self.prev_domain_frame_pos_set = False

        if self.ref_frame_type == "global" and self.frame != "origin":
            raise ValueError("For global reference frame, only 'origin' is currently supported!")

        if self.ref_frame_type != "global" and self.ref_frame_type != "body":
            raise ValueError("Reference frame type must be either 'global' or 'body'!")

        # Build single CasADi function for all constraint types
        self._build_unified_functions()
    
    def _calculate_total_constraints(self) -> int:
        """Calculate total number of constraints from all specifications."""
        total = 0
        for spec in self.constraint_specs:
            if spec["type"] == "joint":
                total += len(spec["indices"])
            elif spec["type"] in ["ee_pos", "ee_ori", "com_pos"]:
                axes = spec.get("axes", [0, 1, 2])
                total += len(axes)
        return total

    def requires_prev_frame(self):
        """Returns a bool indicating if the previous frame is required."""
        if self.frame_domain != self.current_domain_name and self.ref_frame_type == "body":
            return True

        return False

    @property
    def n_constraints(self) -> int:
        """Number of mixed constraints to enforce."""
        return self._n_constraints
    
    @property
    def n_coefficients(self) -> int:
        """Number of Bezier coefficients needed."""
        return self._n_coefficients
    
    def _build_unified_functions(self):
        """Build single CasADi functions that handle all constraint types."""
        import pinocchio.casadi as cpin
        
        # Symbolic variables
        q = ca.SX.sym("q", self.robot.model.nq)
        v = ca.SX.sym("v", self.robot.model.nv)
        
        # Build position and velocity expressions
        pos_expressions = []
        vel_expressions = []
        
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q, v)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        if self.ref_frame_type == "body" and self.frame_domain == self.current_domain_name:
            # Grab the body frame from current domain
            ref_frame_pos = self.robot.cdata.oMf[
                self.robot.get_frame_id(self.frame)].translation
        elif self.requires_prev_frame():
            q_prev_domain = ca.SX.sym("q_prev_domain", self.robot.model.nq)
            cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q_prev_domain)
            ref_frame_pos = self.robot.cdata.oMf[
                self.robot.get_frame_id(self.frame)].translation
        else:
            # Relative to the origin
            ref_frame_pos = np.array([0, 0, 0])

        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)

        for spec in self.constraint_specs:
            if spec["type"] == "joint":
                # Joint constraints
                joint_indices = spec["indices"]
                q_joints = q[self.robot.FLOATING_POS + ca.DM(joint_indices)]
                v_joints = v[self.robot.FLOATING_VEL + ca.DM(joint_indices)]
                pos_expressions.append(q_joints)
                vel_expressions.append(v_joints)
                
            elif spec["type"] == "com_pos":
                # CoM position constraints
                axes = spec.get("axes", [0, 1, 2])
                cpin.centerOfMass(self.robot.cmodel, self.robot.cdata, q, v)
                
                com_pos = self.robot.cdata.com[0][axes] - ref_frame_pos[axes]
                com_vel = self.robot.cdata.vcom[0][axes]
                pos_expressions.append(com_pos)
                vel_expressions.append(com_vel)

            elif spec["type"] == "ee_pos":
                # End effector position constraints
                frame = spec["frame"]
                axes = spec.get("axes", [0, 1, 2])
                frame_id = self.robot.get_frame_id(frame)
                
                # Get frame position and velocity
                pos = (self.robot.cdata.oMf[frame_id].translation - 
                       ref_frame_pos[axes])
                
                frame_vel = cpin.getFrameVelocity(
                    self.robot.cmodel, self.robot.cdata, frame_id, pin.LOCAL
                )
                vel = frame_vel.linear
                
                pos_expressions.append(pos[axes])
                vel_expressions.append(vel[axes])
                
            elif spec["type"] == "ee_ori":
                # End effector orientation constraints
                frame = spec["frame"]
                axes = spec.get("axes", [0, 1, 2])
                frame_id = self.robot.get_frame_id(frame)
                
                # Get frame orientation and convert to Euler angles
                ori = self.robot.cdata.oMf[frame_id].rotation
                frame_euler = matrix_to_rpy_symbolic(ori)
                
                # Get frame angular velocity from Pinocchio
                frame_vel = cpin.getFrameVelocity(
                    self.robot.cmodel, self.robot.cdata, frame_id, pin.LOCAL
                )
                ang_vel = frame_vel.angular
                
                # Convert angular velocity to Euler rates using the transformation
                # This ensures proper equality constraint between Euler rates and
                # the derivative of the Bezier polynomial
                euler_rates = angular_velocity_to_euler_rate_symbolic(
                    frame_euler, ang_vel
                )
                
                pos_expressions.append(frame_euler[axes])
                vel_expressions.append(euler_rates[axes])
        
        # Concatenate all expressions
        unified_pos = ca.vertcat(*pos_expressions)
        unified_vel = ca.vertcat(*vel_expressions)
        
        # Create single CasADi functions
        if self.requires_prev_frame():
            self.unified_position_function = ca.Function(
                "mixed_pos", [q, q_prev_domain], [unified_pos], ["q", "q_prev_domain"], ["position"]
            )
            self.unified_velocity_function = ca.Function(
                "mixed_vel", [q, v, q_prev_domain], [unified_vel], ["q", "v", "q_prev_domain"], ["velocity"]
            )
        else:
            self.unified_position_function = ca.Function(
                "mixed_pos", [q], [unified_pos], ["q"], ["position"]
            )
            self.unified_velocity_function = ca.Function(
                "mixed_vel", [q, v], [unified_vel], ["q", "v"], ["velocity"]
            )
    
    def get_target_values(self, x, u, S, node_idx, *args):
        """Get target values for all constraint types using unified functions."""
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        v = x[self.index_key["v"][0]:self.index_key["v"][1]]

        if self.requires_prev_frame() and len(args) == 0:
            raise ValueError("Virtual constraint requires additional nodes, but none were passed!")

        q_prev_domain = args[0][self.index_key["q"][0]:self.index_key["q"][1]] if args else None

        # Use the unified functions
        if self.requires_prev_frame():
            q_target = self.unified_position_function(q, q_prev_domain)
            v_target = self.unified_velocity_function(q, v, q_prev_domain)
        else:
            q_target = self.unified_position_function(q)
            v_target = self.unified_velocity_function(q, v)
        
        return q_target, v_target




