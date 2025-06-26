import numpy as np
import casadi as ca
from typing import Dict, List, Optional
from src.constraints.base import AuxiliaryConstraint
from src.robot import Robot


class JointVirtualConstraint(AuxiliaryConstraint):
    """
    Virtual constraint using Bezier polynomials for trajectory tracking.
    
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
        self.robot = robot
        self.bezier_degree = bezier_degree
        self.enforce_velocity = enforce_velocity
        self.target_joints = target_joints
        self.n_constraints = len(target_joints)
        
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

        #relax the velocity constraints
        if enforce_velocity:
            lb[self.n_constraints:] = -1e-3
            ub[self.n_constraints:] = 1e-3
        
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
    
    
    def coeffs_for_joint(self, j, S):
          """Return the (bezier_degree+1)-vector for joint j."""
          start_idx, end_idx = self.index_key["bezier_coeffs"]
          step   = self.bezier_degree + 1          # 6 if degree = 5
          start  = j * step + start_idx
          return S[start : start + step]  # contiguous slice
        

    def constraint_function(self, x, u, S, node_idx):
          total_nodes = int(self.parameters.get("nodes", 1))
          q = x[self.index_key["q"][0]: self.index_key["q"][1]]
          v = x[self.index_key["v"][0]: self.index_key["v"][1]]

          q_target = q[self.robot.FLOATING_POS + ca.DM(self.target_joints)]
          v_target = v[self.robot.FLOATING_VEL + ca.DM(self.target_joints)]

  
          t_norm = 0.0 if total_nodes == 1 else node_idx / (total_nodes - 1)

          g = []
          for i in range(self.n_constraints):
               bez = self.bezier_function(t_norm, self.coeffs_for_joint(i, S))
               g.append(q_target[i] - bez)

          if self.enforce_velocity:
               T = S[self.index_key["T"][0]]           # scalar
               for i in range(self.n_constraints):
                    dbez = self.bezier_derivative_function(t_norm,
                                                            self.coeffs_for_joint(i, S))
                    g.append(v_target[i] - dbez / ca.fmax(T, 1e-8))

          return ca.vertcat(*g)

    
    
    def get_auxiliary_variables(self) -> Dict[str, int]:
        """
        Get auxiliary variables needed for this constraint.
        
        Returns:
            Dictionary mapping variable names to their sizes
        """
        # We need Bezier coefficients for each constraint dimension
        return {"bezier_coeffs": self.n_coefficients}
    
    def get_initial_guess_for_coefficients(self,
                                          initial_trajectory: np.ndarray,
                                          times: np.ndarray) -> np.ndarray:
        """
        Generate initial guess for Bezier coefficients from trajectory data.
        
        Args:
            initial_trajectory: Initial trajectory data [n_constraints, n_points]
            times: Time points [n_points]
            
        Returns:
            Initial guess for Bezier coefficients [n_constraints, degree+1]
        """
        coeffs_guess = np.zeros((self.n_constraints, self.bezier_degree + 1))
        
        for i in range(self.n_constraints):
            if initial_trajectory.shape[1] > 0:
                mid_value = initial_trajectory[i, initial_trajectory.shape[1]//2]
            else:
                mid_value = 0.0
            
            # Set all coefficients to the same value for a constant trajectory
            coeffs_guess[i, :] = mid_value
        
        return coeffs_guess.flatten()


