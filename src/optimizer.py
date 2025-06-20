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

    def setup_problem(self, hybrid_system):
        """Setup the optimization problem."""
        nstates = self.robot.nq + self.robot.nv

        domain_node_ranges = hybrid_system.get_domain_node_ranges()

        cost = 0

        # Iterate through the domains
        for name, domain in hybrid_system.domains.items():
            start, stop = domain_node_ranges[name]
            N = stop - start
            force_dof = domain.force_dof

            # Decision variables
            self.variables[name] = (self.opti.variable(nstates, N),
                                    self.opti.variable(self.robot.nj_act + force_dof*len(domain.contact_frames), N),
                                    self.opti.variable(domain.aux_index))

            X = self.variables[name][0]
            U = self.variables[name][1]
            S = self.variables[name][2]

            # Set the initial guess for the states
            if domain.x_guess is not None:
                if domain.x_guess.ndim > 1:
                    self.opti.set_initial(X, domain.x_guess)
                elif domain.x_guess.ndim == 1:
                    for i in range(N):
                        self.opti.set_initial(X[:, i], domain.x_guess)
                else:
                    raise ValueError("Invalid x_guess shape!")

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
                        if i < domain_node_ranges[name][1]-1:
                            print("adding dynamics to node", i)
                            self.opti.subject_to(constraint.evaluate(X[:, i], U[:, i], X[:, i + 1], S) == np.zeros(nstates))
                    elif constraint.get_constraint_type() == ConstraintType.STATE:
                        if constraint.is_equality:
                            lb, ub = constraint.get_bounds()
                            self.opti.subject_to(self.opti.bounded(lb, constraint.evaluate(X[:, i], S), ub))
                        else:
                            lb, ub = constraint.get_bounds()
                            self.opti.subject_to(self.opti.bounded(lb, constraint.evaluate(X[:, i], S), ub))
                    elif constraint.get_constraint_type() == ConstraintType.INPUT:
                        if constraint.is_equality:
                            self.opti.subject_to(constraint.evaluate(U[:, i]) == constraint.get_bounds()[0])
                        else:
                            lb, ub = constraint.get_bounds()
                            self.opti.subject_to(self.opti.bounded(lb, constraint.evaluate(U[:, i]), ub))
                    elif constraint.get_constraint_type() == ConstraintType.AUXILIARY:
                        if i == domain_node_ranges[name][0]:
                            # Only set the auxiliary constraints once in a domain
                            if constraint.is_equality:
                                lb, ub = constraint.get_bounds()
                                self.opti.subject_to(self.opti.bounded(lb, constraint.evaluate(S), ub))
                            else:
                                lb, ub = constraint.get_bounds()
                                self.opti.subject_to(self.opti.bounded(lb, constraint.evaluate(S), ub))
                    else:
                        raise NotImplementedError

                # --------------------------------- #
                # ------------- Cost -------------- #
                # --------------------------------- #
                # Add costs for each node in this domain
                costs = domain.get_costs_for_node(i)
                for cost_term in costs:
                    cost += cost_term.evaluate(X[:, i], U[:, i], S)

        # Iterate through the edges
        for name, edge in hybrid_system.edges.items():
            # --------------------------------- #
            # ---------- Constraints ---------- #
            # --------------------------------- #

            prev_domain_name = edge.to_domain.name()
            next_domain_name = edge.to_domain.name()

            Xk = self.variables[prev_domain_name][0][:, -1]
            Uk = self.variables[prev_domain_name][1][:, -1]
            Sk = self.variables[prev_domain_name][2][:, -1]
            Xkp1 = self.variables[next_domain_name][0][:, 0]

            # Iterate through the constraints for this node
            for constraint in edge.constraints:
                if constraint.get_constraint_type() == ConstraintType.DYNAMICS:
                    lb, ub = constraint.get_bounds()
                    self.opti.subject_to(self.opti.bounded(constraint.evaluate(Xk, Uk, Xkp1, Sk), ub))
                else:
                    raise ValueError("Edge nodes only support dynamics constraints!")


        self.opti.minimize(cost)

    def solve(self, hybrid_system):
        """Solve the optimization problem."""
        self.setup_problem(hybrid_system)
            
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
        # print(f"debug: {self.opti.debug.value()}")
        for name, domain in hybrid_system.domains.items():
            # parsed_sol[name] = {'x': self.opti.debug.value(self.variables[name][0]),
            #                     'u': self.opti.debug.value(self.variables[name][1]),
            #                     'S': self.opti.debug.value(self.variables[name][2])}
            parsed_sol[name] = {'x': sol.value(self.variables[name][0]),
                                'u': sol.value(self.variables[name][1]),
                                'S': sol.value(self.variables[name][2])}

        return parsed_sol