from typing import Tuple
import numpy as np
import casadi as ca

from src.constraints.constraints import ConstraintType
from .robot import Robot

class TrajectoryOptimizer:
    """Class for solving trajectory optimization problems."""
    
    def __init__(self, robot: Robot):
        """Create the optimizer object.
        T (float): Total time (seconds).
        robot (Robot): The robot object to optimize.
        N (int): Number of shooting nodes.
        """
        self.robot = robot

        # Create optimizer
        self.opti = ca.Opti()

        self.variables: dict[str, Tuple] = {}

    def setup_problem(self, x0, xf, hybrid_system):
        """Setup the optimization problem."""
        # Setup the size

        # Decision variables
        # TODO: Can I keep this as a matrix?
        nstates = self.robot.nq + self.robot.nv

        domain_node_ranges = hybrid_system.get_domain_node_ranges()

        # Iterate through the domains
        for name, domain in hybrid_system.domains.items():
            start, stop = domain_node_ranges[name]
            N = stop - start
            self.variables[name] = (self.opti.variable(nstates, N + 1),
                                    self.opti.variable(self.robot.nj_act, N),
                                    self.opti.variable(domain.aux_index))

            X = self.variables[name][0]
            U = self.variables[name][1]
            S = self.variables[name][2]

            # Iterate through the nodes for this domain
            for i in range(*domain_node_ranges[name]):
                # --------------------------------- #
                # ---------- Constraints ---------- #
                # --------------------------------- #
                # Get the constraints at this node:
                constraints = domain.get_constraints_for_node(i)
                # Iterate through the constraints for this node
                for constraint in constraints:
                    if constraint.get_constraint_type() == ConstraintType.DYNAMICS:
                        print(f"dynamics i: {i}")
                        self.opti.subject_to(constraint.evaluate(X[:, i], U[:, i], X[:, i + 1], S) == np.zeros(nstates))
                    elif constraint.get_constraint_type() == ConstraintType.STATE:
                        if constraint.is_equality:
                            print(f"eq state i: {i}")
                            self.opti.subject_to(constraint.evaluate(X[:, i], S) == constraint.get_bounds()[0])
                        else:
                            print(f"ineq state i: {i}")
                            lb, ub = constraint.get_bounds()
                            self.opti.subject_to(self.opti.bounded(lb, constraint.evaluate(X[:, i], S), ub))
                    elif constraint.get_constraint_type() == ConstraintType.INPUT:
                        if constraint.is_equality:
                            print(f"eq input i: {i}")
                            self.opti.subject_to(constraint.evaluate(U[:, i]) == constraint.get_bounds()[0])
                        else:
                            print(f"ineq input i: {i}")
                            lb, ub = constraint.get_bounds()
                            self.opti.subject_to(self.opti.bounded(lb, constraint.evaluate(U[:, i]), ub))
                    elif constraint.get_constraint_type() == ConstraintType.AUXILIARY:
                        if i == domain_node_ranges[name][0]:
                            # Only set the auxiliary constraints once in a domain
                            if constraint.is_equality:
                                print(f"eq aux i: {i}")
                                self.opti.subject_to(constraint.evaluate(S) == constraint.get_bounds()[0])
                            else:
                                print(f"ineq aux i: {i}")
                                lb, ub = constraint.get_bounds()
                                self.opti.subject_to(self.opti.bounded(lb, constraint.evaluate(S), ub))
                    else:
                        raise NotImplementedError

        # --------------------------------- #
        # ------------- Cost -------------- #
        # --------------------------------- #
        cost = 0
        # Iterate through the domains and add their costs
        for name, domain in hybrid_system.domains.items():
            start, stop = domain_node_ranges[name]
            X = self.variables[name][0]
            U = self.variables[name][1]
            S = self.variables[name][2]

            # Add costs for each node in this domain
            for i in range(start, stop):
                costs = domain.get_costs_for_node(i)
                for cost_term in costs:
                    cost += cost_term.evaluate(X[:, i], U[:, i], S)
            
        self.opti.minimize(cost)

    def solve(self, x0, xf, hybrid_system):
        """Solve the optimization problem."""
        self.setup_problem(x0, xf, hybrid_system)
            
        # Set solver options for better numerical stability
        p_opts = {"expand": True}       # TODO: What does this do?
        s_opts = {"max_iter": 1000}
        self.opti.solver('ipopt', p_opts, s_opts)
        
        # Solve the problem
        sol = self.opti.solve()

        return self.parse_solution(hybrid_system, sol), sol.value(self.opti.f)

    def parse_solution(self, hybrid_system, sol):
        parsed_sol : dict[dict[str, np.ndarray]] = {}
        # Iterate through the domains
        for name, domain in hybrid_system.domains.items():
            parsed_sol[name] = {'x': sol.value(self.variables[name][0]),
                                'u': sol.value(self.variables[name][1]),
                                'S': sol.value(self.variables[name][2])}

        return parsed_sol