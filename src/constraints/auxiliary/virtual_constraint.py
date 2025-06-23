import numpy as np
import casadi as ca
from typing import Dict, List, Optional
from src.constraints.base import AuxiliaryConstraint
from src.robot import Robot


class BezierVirtualConstraint(AuxiliaryConstraint):
    """
    Virtual constraint using Bezier polynomials for trajectory tracking.
    
    This constraint adds Bezier polynomial coefficients as auxiliary decision 
    variables and enforces equality constraints that ensure:
    - bezier(time/total_time) = q (position tracking)
    - derivative(time/total_time) = dq (velocity tracking)
    
    Can be used for joint-level or end-effector-level virtual constraints.
    """
    
    def __init__(self, name: str, robot: Robot, index_key: Dict,
                 target_joints: Optional[List[int]] = None,
                 target_frame: Optional[str] = None,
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
                          (for joint-level constraints)
            target_frame: Frame name for end-effector constraints 
                         (for frame-level constraints)
            bezier_degree: Degree of Bezier polynomials
            enforce_velocity: Whether to enforce velocity constraints
            parameters: Additional parameters
        """
        self.robot = robot
        self.bezier_degree = bezier_degree
        self.enforce_velocity = enforce_velocity
        
        # Determine constraint type and setup
        if target_joints is not None and target_frame is not None:
            raise ValueError("Cannot specify both target_joints and target_frame")
        elif target_joints is not None:
            self.virtual_constraint_type = "joint"
            self.target_joints = target_joints
            self.n_constraints = len(target_joints)
        elif target_frame is not None:
            self.virtual_constraint_type = "frame"
            self.target_frame = target_frame
            # For frame constraints, we typically constrain 3D position (x, y, z)
            self.n_constraints = 3
        else:
            raise ValueError("Must specify either target_joints or target_frame")
        
        # Calculate number of Bezier coefficients needed
        self.n_coefficients = self.n_constraints * (bezier_degree + 1)
        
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
        
        super().__init__(
            name=name,
            is_equality=True,
            lb=lb,
            ub=ub,
            index_key=index_key,
            parameters=parameters or {}
        )
        
        # Build CasADi functions for Bezier evaluation
        self._build_bezier_functions()
    
    def _build_bezier_functions(self):
        """Build CasADi functions for Bezier polynomial evaluation."""
        # Symbolic variables
        t = ca.SX.sym("t", 1)  # Normalized time [0, 1]
        coeffs = ca.SX.sym("coeffs", self.bezier_degree + 1)  # Bezier coefficients
        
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
        
        # Evaluate Bezier derivative
        bezier_deriv = 0.0
        if self.bezier_degree > 0:
            for i in range(self.bezier_degree):
                deriv_coeff = self.bezier_degree * (coeffs[i + 1] - coeffs[i])
                bezier_deriv += deriv_coeff * bernstein_poly(
                    t, i, self.bezier_degree - 1
                )
        
        # Create CasADi functions
        self.bezier_function = ca.Function(
            "bezier", [t, coeffs], [bezier_val], ["t", "coeffs"], ["value"]
        )
        self.bezier_derivative_function = ca.Function(
            "bezier_deriv", [t, coeffs], [bezier_deriv], 
            ["t", "coeffs"], ["derivative"]
        )
    
    def _get_bezier_coefficients(self, S: np.ndarray) -> np.ndarray:
        """Extract Bezier coefficients from auxiliary variables."""
        # Coefficients are stored in S after the time variable
        # Assuming "T" is the first auxiliary variable
        start_idx = self.index_key.get("T", [0, 1])[1]  # End of T variable
        end_idx = start_idx + self.n_coefficients
        coeffs_flat = S[start_idx:end_idx]
        
        # For CasADi MX variables, reshape takes a single tuple argument
        return coeffs_flat.reshape((self.n_constraints, self.bezier_degree + 1))
    
    def _evaluate_joint_constraints(self, x: np.ndarray, S: np.ndarray, 
                                  node_idx: int, total_nodes: int) -> np.ndarray:
        """Evaluate joint-level virtual constraints."""
        # Extract joint positions and velocities
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        v = x[self.index_key["v"][0]:self.index_key["v"][1]]
        
        # Get target joint positions and velocities
        q_target = q[self.robot.FLOATING_POS + np.array(self.target_joints)]
        v_target = v[self.robot.FLOATING_VEL + np.array(self.target_joints)]
        
        # Get Bezier coefficients
        bezier_coeffs = self._get_bezier_coefficients(S)
        
        # Normalized time
        t_norm = node_idx / (total_nodes - 1) if total_nodes > 1 else 0.0
        
        # Evaluate Bezier constraints
        constraints = []
        
        # Position constraints
        for i in range(self.n_constraints):
            bezier_val = self.bezier_function(t_norm, bezier_coeffs[i, :])
            constraints.append(q_target[i] - bezier_val)
        
        # Velocity constraints (if enabled)
        if self.enforce_velocity:
            # Get total time for scaling
            T = S[self.index_key["T"][0]:self.index_key["T"][1]]
            
            for i in range(self.n_constraints):
                bezier_deriv = self.bezier_derivative_function(
                    t_norm, bezier_coeffs[i, :]
                )
                # Scale by total time since Bezier is parameterized on [0, 1]
                scaled_deriv = bezier_deriv / T
                constraints.append(v_target[i] - scaled_deriv)
        
        return ca.vertcat(*constraints)
    
    def _evaluate_frame_constraints(self, x: np.ndarray, S: np.ndarray,
                                  node_idx: int, total_nodes: int) -> np.ndarray:
        """Evaluate frame-level (end-effector) virtual constraints."""
        # Extract joint positions
        q = x[self.index_key["q"][0]:self.index_key["q"][1]]
        v = x[self.index_key["v"][0]:self.index_key["v"][1]]
        
        # Get frame position and velocity using Pinocchio
        import pinocchio as pin
        
        # Update robot configuration
        self.robot.data.q = q
        self.robot.data.v = v
        pin.computeJointJacobians(self.robot.model, self.robot.data, q)
        pin.updateFramePlacements(self.robot.model, self.robot.data)
        
        # Get frame position
        frame_id = self.robot.model.getFrameId(self.target_frame)
        frame_pos = self.robot.data.oMf[frame_id].translation
        
        # Get frame velocity (simplified - could be improved)
        frame_vel = np.zeros(3)  # Placeholder - would need proper velocity computation
        
        # Get Bezier coefficients
        bezier_coeffs = self._get_bezier_coefficients(S)
        
        # Normalized time
        t_norm = node_idx / (total_nodes - 1) if total_nodes > 1 else 0.0
        
        # Evaluate Bezier constraints
        constraints = []
        
        # Position constraints (x, y, z)
        for i in range(3):
            bezier_val = self.bezier_function(t_norm, bezier_coeffs[i, :])
            constraints.append(frame_pos[i] - bezier_val)
        
        # Velocity constraints (if enabled)
        if self.enforce_velocity:
            T = S[self.index_key["T"][0]:self.index_key["T"][1]]
            
            for i in range(3):
                bezier_deriv = self.bezier_derivative_function(
                    t_norm, bezier_coeffs[i, :]
                )
                scaled_deriv = bezier_deriv / T
                constraints.append(frame_vel[i] - scaled_deriv)
        
        return ca.vertcat(*constraints)
    
    def constraint_function(self, x: np.ndarray, u: np.ndarray, S: np.ndarray, 
                          node_idx: int) -> np.ndarray:
        """
        Evaluate virtual constraint.
        
        Args:
            x: State vector
            u: Input vector (unused)
            S: Auxiliary variables (contains Bezier coefficients)
            node_idx: Current node index
            
        Returns:
            Constraint values (should be zero for equality)
        """
        # Get total number of nodes from parameters
        total_nodes = self.parameters.get("nodes", 1)
        
        if self.virtual_constraint_type == "joint":
            return self._evaluate_joint_constraints(x, S, node_idx, total_nodes)
        else:  # frame
            return self._evaluate_frame_constraints(x, S, node_idx, total_nodes)
    
    def get_auxiliary_variables(self) -> Dict[str, int]:
        """
        Get auxiliary variables needed for this constraint.
        
        Returns:
            Dictionary mapping variable names to their sizes
        """
        # We need Bezier coefficients for each constraint dimension
        return {"bezier_coeffs": self.n_coefficients}
    
    def get_initial_guess_for_coefficients(self, initial_trajectory: np.ndarray,
                                         times: np.ndarray) -> np.ndarray:
        """
        Generate initial guess for Bezier coefficients from trajectory data.
        
        Args:
            initial_trajectory: Initial trajectory data [n_constraints, n_points]
            times: Time points [n_points]
            
        Returns:
            Initial guess for Bezier coefficients [n_constraints, degree+1]
        """
        # For now, use a simple constant trajectory as initial guess
        # This avoids numerical issues that might arise from complex interpolation
        coeffs_guess = np.zeros((self.n_constraints, self.bezier_degree + 1))
        
        for i in range(self.n_constraints):
            # Use the middle value of the trajectory as a constant
            if initial_trajectory.shape[1] > 0:
                mid_value = initial_trajectory[i, initial_trajectory.shape[1]//2]
            else:
                mid_value = 0.0
            
            # Set all coefficients to the same value for a constant trajectory
            coeffs_guess[i, :] = mid_value
        
        return coeffs_guess.flatten()


class JointVirtualConstraint(BezierVirtualConstraint):
    """
    Convenience class for joint-level virtual constraints.
    """
    
    def __init__(self, name: str, robot: Robot, index_key: Dict,
                 target_joints: List[int], bezier_degree: int = 5,
                 enforce_velocity: bool = True, parameters: Optional[Dict] = None):
        """
        Initialize joint virtual constraint.
        
        Args:
            name: Constraint name
            robot: Robot object
            index_key: Variable index dictionary
            target_joints: List of joint indices to constrain
            bezier_degree: Degree of Bezier polynomials
            enforce_velocity: Whether to enforce velocity constraints
            parameters: Additional parameters
        """
        super().__init__(
            name=name,
            robot=robot,
            index_key=index_key,
            target_joints=target_joints,
            bezier_degree=bezier_degree,
            enforce_velocity=enforce_velocity,
            parameters=parameters
        )


class FrameVirtualConstraint(BezierVirtualConstraint):
    """
    Convenience class for frame-level (end-effector) virtual constraints.
    """
    
    def __init__(self, name: str, robot: Robot, index_key: Dict,
                 target_frame: str, bezier_degree: int = 5,
                 enforce_velocity: bool = True, parameters: Optional[Dict] = None):
        """
        Initialize frame virtual constraint.
        
        Args:
            name: Constraint name
            robot: Robot object
            index_key: Variable index dictionary
            target_frame: Frame name for end-effector constraints
            bezier_degree: Degree of Bezier polynomials
            enforce_velocity: Whether to enforce velocity constraints
            parameters: Additional parameters
        """
        super().__init__(
            name=name,
            robot=robot,
            index_key=index_key,
            target_frame=target_frame,
            bezier_degree=bezier_degree,
            enforce_velocity=enforce_velocity,
            parameters=parameters
        )
