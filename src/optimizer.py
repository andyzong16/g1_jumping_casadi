import numpy as np
import casadi as ca


class TrajectoryOptimizer:
    """Class for solving trajectory optimization problems."""
    
    def __init__(self, dynamics, N=50, dt=0.01):
        self.dynamics = dynamics
        self.N = N  # Number of shooting nodes
        self.dt = dt  # Time step
        
        # Create optimizer
        self.opti = ca.Opti()
        
    def setup_problem(self, x0, xf, swing_params):
        """Setup the optimization problem."""
        # Decision variables
        X = self.opti.variable(self.dynamics.robot.nq + self.dynamics.robot.nv, self.N + 1)
        U = self.opti.variable(self.dynamics.robot.nj_act, self.N)
        
        # Initial condition constraint (soft with better scaling)
        initial_cost = 100 * ca.sumsqr((X[:, 0] - x0) / (np.abs(x0) + 1e-6))
        
        # Dynamics constraints (using original dynamics with fallback)
        dynamics_cost = 0
        for k in range(self.N):
            # Use original dynamics for optimization
            x_next = self.dynamics.discrete_dynamics(X[:, k], U[:, k], self.dt)
            dynamics_cost += 10 * ca.sumsqr(X[:, k + 1] - x_next)
            
        # Terminal condition constraint (soft with better scaling)
        terminal_cost = 100 * ca.sumsqr((X[:, -1] - xf) / (np.abs(xf) + 1e-6))
        
        # Input constraints (softer bounds)
        for k in range(self.N):
            self.opti.subject_to(
                self.opti.bounded(
                    -self.dynamics.robot.torque_lims * 0.8,  # Slightly softer bounds
                    U[:, k],
                    self.dynamics.robot.torque_lims * 0.8
                )
            )
            
        # Cost function with better scaling
        cost = initial_cost + dynamics_cost + terminal_cost
        
        for k in range(self.N):
            # Control effort cost (reduced weight)
            cost += 0.01 * ca.sumsqr(U[:, k])
            
            # State cost (reduced weight)
            cost += 0.001 * ca.sumsqr((X[:, k] - xf) / (np.abs(xf) + 1e-6))
            
        self.opti.minimize(cost)
        
        # Store variables
        self.X = X
        self.U = U
        
    def solve(self, x0=None, xf=None, swing_params=None):
        """Solve the optimization problem."""
        if x0 is not None and xf is not None and swing_params is not None:
            self.setup_problem(x0, xf, swing_params)
            
        # Set solver options for better numerical stability
        self.opti.solver('ipopt', {
            'ipopt.print_level': 0,
            'print_time': 0,
            'ipopt.sb': 'yes',
            'ipopt.max_iter': 500,  # Reduced max iterations
            'ipopt.tol': 1e-4,      # Relaxed tolerance
            'ipopt.acceptable_tol': 1e-3,  # Relaxed acceptable tolerance
            'ipopt.hessian_approximation': 'limited-memory'
        })
        
        # Solve the problem
        try:
            sol = self.opti.solve()
            return {
                'x': sol.value(self.X),
                'u': sol.value(self.U),
                'success': True,
                'cost': sol.value(self.opti.f)
            }
        except Exception as e:
            print(f"Optimization failed: {e}")
            return {
                'x': self.opti.debug.value(self.X),
                'u': self.opti.debug.value(self.U),
                'success': False,
                'cost': float('inf')
            } 