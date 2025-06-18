import numpy as np
import casadi as ca

from .robot import Robot

class TrajectoryOptimizer:
    """Class for solving trajectory optimization problems."""
    
    def __init__(self, robot: Robot, T: float, N : int = 50):
        """Create the optimizer object.
        T (float): Total time (seconds).
        robot (Robot): The robot object to optimize.
        N (int): Number of shooting nodes.
        """
        self.N = N
        self.T = T

        self.dt = T / N     # Per node dt

        self.robot = robot

        # Create optimizer
        self.opti = ca.Opti()
        
    def setup_problem(self, x0, xf, domains):
        """Setup the optimization problem."""
        # Decision variables
        # TODO: Can I keep this as a matrix?
        X = self.opti.variable(self.robot.nq + self.robot.nv, self.N + 1)
        U = self.opti.variable(self.robot.nj_act, self.N)
        opti_dt = self.opti.parameter()
        self.opti.set_value(opti_dt, self.dt)

        # --------------------------------- #
        # ---------- Constraints ---------- #
        # --------------------------------- #
        # TODO: Loop through the domains and nodes
        # Initial condition constraints
        self.add_initial_condition(x0, X, U)

        # Dynamics constraints
        # self.add_dynamics(X, U, opti_dt)
        
        # Input constraints

        # Joint limit constraints

        # Velocity constraints

        # Periodic

        # Guard

        # --------------------------------- #
        # ------------- Cost -------------- #
        # --------------------------------- #
        cost = 0
            
        self.opti.minimize(cost)
        
        # Store variables
        self.X = X
        self.U = U

    def add_dynamics(self, X, U, dt):
        """Add the (discrete) dynamics constraints."""
        for i in range(self.N):
            self.opti.subject_to(
                X[:self.robot.nq, i + 1], X[self.robot.nq:, i + 1] ==
                                          self.robot.discrete_dynamics(X[:self.robot.nq, i], X[self.robot.nq:, i], U[:, i], dt)
            )

    def add_initial_condition(self, x0, X, U):
        """Add the initial condition constraints."""
        assert x0.shape[0] == self.robot.nq + self.robot.nv
        self.opti.subject_to(X[:, 0] == x0)

    def solve(self, x0, xf, swing_params=None):
        """Solve the optimization problem."""
        self.setup_problem(x0, xf, swing_params)
            
        # Set solver options for better numerical stability
        p_opts = {"expand": True}       # TODO: What does this do?
        s_opts = {"max_iter": 1000}
        self.opti.solver('ipopt', p_opts, s_opts)
        
        # Solve the problem
        sol = self.opti.solve()
        return {
                'x': sol.value(self.X),
                # 'u': sol.value(self.U),
                'success': True,
                'cost': sol.value(self.opti.f)
            }
        # try:
        #     sol = self.opti.solve()
        #     print(f"============ Optimization Complete! ============"
        #           f"Total iterations: {sol.stats.iter_count}.")
        #     return {
        #         'x': sol.value(self.X),
        #         'u': sol.value(self.U),
        #         'success': True,
        #         'cost': sol.value(self.opti.f)
        #     }
        # except Exception as e:
        #     print(f"Optimization failed: {e}")
            # return {
            #     'x': self.opti.debug.value(self.X),
            #     'u': self.opti.debug.value(self.U),
            #     'success': False,
            #     'cost': float('inf')
            # }