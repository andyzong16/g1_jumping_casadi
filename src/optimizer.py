from typing import Tuple, List
import numpy as np
import casadi as ca
import yaml
from collections import OrderedDict

from src.constraints import ConstraintType
from .robot import Robot


# Custom YAML representer to format arrays as single lines
class SingleLineArrayDumper(yaml.Dumper):
    def represent_list(self, data):
        # For bounds arrays, format as single line
        if len(data) > 0 and isinstance(data[0], (int, float)):
            return self.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)
        else:
            return self.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=False)
    
    def represent_dict(self, data):
        return self.represent_mapping('tag:yaml.org,2002:map', data, flow_style=False)
    
    def represent_ordereddict(self, data):
        return self.represent_mapping('tag:yaml.org,2002:map', data, flow_style=False)


SingleLineArrayDumper.add_representer(list, SingleLineArrayDumper.represent_list)
SingleLineArrayDumper.add_representer(dict, SingleLineArrayDumper.represent_dict)
SingleLineArrayDumper.add_representer(OrderedDict, SingleLineArrayDumper.represent_ordereddict)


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
            self.variables[name] = (
                self.opti.variable(nstates, N),
                self.opti.variable(self.robot.nj_act + force_dof*len(domain.contact_frames), N),
                self.opti.variable(domain.aux_index)
            )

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

            # Set initial values for auxiliary variables
            if domain.aux_index > 0:
                S_init = np.zeros(domain.aux_index)
                
                # Set initial value for time variable T
                if "T" in domain.index_key:
                    T_idx = domain.index_key["T"]
                    S_init[T_idx[0]:T_idx[1]] = 0.4  # Default time of 0.4 seconds
                
                # Set initial values for Bezier coefficients
                if "bezier_coeffs" in domain.index_key:
                    bezier_idx = domain.index_key["bezier_coeffs"]
                    n_bezier = bezier_idx[1] - bezier_idx[0]
                    
                    # Get initial joint positions from x_guess for Bezier coefficients
                    if domain.x_guess is not None:
                        # Extract joint positions from initial guess
                        base_size = self.robot.FLOATING_POS if not self.robot.planar else self.robot.PLANAR_FLOATING_POS
                        q_init = domain.x_guess[base_size:base_size + self.robot.nj_act]
                        
                        # Set all Bezier coefficients to the initial joint positions
                        # This creates a constant trajectory as initial guess
                        bezier_degree = 5  # Default degree
                        n_constraints = n_bezier // (bezier_degree + 1)
                        
                        for i in range(n_constraints):
                            if i < len(q_init):
                                joint_val = q_init[i]
                            else:
                                joint_val = 0.0
                            
                            # Set all coefficients for this joint to the same value
                            start_coeff = i * (bezier_degree + 1)
                            end_coeff = (i + 1) * (bezier_degree + 1)
                            S_init[bezier_idx[0] + start_coeff:bezier_idx[0] + end_coeff] = joint_val
                
                self.opti.set_initial(S, S_init)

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
                            self.opti.subject_to(
                                constraint.evaluate(X[:, i], U[:, i], X[:, i + 1], S) == np.zeros(nstates)
                            )
                    elif constraint.get_constraint_type() == ConstraintType.ACCELERATIONS:
                        if i < domain_node_ranges[name][1]-1:
                            self.opti.subject_to(
                                constraint.evaluate(X[:, i], U[:, i], X[:, i + 1], S) == np.zeros(self.robot.nj_act)
                            )
                    elif constraint.get_constraint_type() == ConstraintType.STATE:
                        if constraint.is_equality:
                            lb, ub = constraint.get_bounds()
                            self.opti.subject_to(self.opti.bounded(lb, constraint.evaluate(X[:, i], S), ub))
                        else:
                            lb, ub = constraint.get_bounds()
                            self.opti.subject_to(
                                self.opti.bounded(lb, constraint.evaluate(X[:, i], S), ub)
                            )
                    elif constraint.get_constraint_type() == ConstraintType.INPUT:
                        if constraint.is_equality:
                            self.opti.subject_to(
                                constraint.evaluate(U[:, i]) == constraint.get_bounds()[0]
                            )
                        else:
                            lb, ub = constraint.get_bounds()
                            self.opti.subject_to(
                                self.opti.bounded(lb, constraint.evaluate(U[:, i]), ub)
                            )
                    elif constraint.get_constraint_type() == ConstraintType.AUXILIARY:
                        #check 
                        # if i == domain_node_ranges[name][0]:
                            # Only set the auxiliary constraints once in a domain
                        if constraint.is_equality:
                            lb, ub = constraint.get_bounds()
                            self.opti.subject_to(self.opti.bounded(lb, constraint.evaluate(X[:,i],U[:, i],S,i), ub))
                        else:
                            lb, ub = constraint.get_bounds()
                            self.opti.subject_to(

                                self.opti.bounded(lb, constraint.evaluate(X[:,i],U[:, i],S,i), ub)
                            )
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

            prev_domain_name = edge.from_domain.name
            next_domain_name = edge.to_domain.name

            Xk = self.variables[prev_domain_name][0][:, -1]
            Uk = self.variables[prev_domain_name][1][:, -1]
            Sk = self.variables[prev_domain_name][2][:, -1]
            Xkp1 = self.variables[next_domain_name][0][:, 0]

            # Iterate through the constraints for this node
            for constraint in edge.constraints:
                if constraint.get_constraint_type() == ConstraintType.DYNAMICS:
                    lb, ub = constraint.get_bounds()
                    self.opti.subject_to(self.opti.bounded(lb, constraint.evaluate(Xk, Uk, Xkp1, Sk), ub))
                else:
                    raise ValueError("Edge nodes only support dynamics constraints!")

        self.opti.minimize(cost)

    def solve(self, hybrid_system):
        """Solve the optimization problem."""
        self.setup_problem(hybrid_system)
            
        # Set solver options for better numerical stability
        p_opts = {"expand": True}       # TODO: What does this do?
        s_opts = {"max_iter": 3000,"constr_viol_tol": 1e-2}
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

    def export_nlp(self, hybrid_system, filename: str):
        """Export the NLP constraints and bounds to a YAML file.
        
        Args:
            hybrid_system: The hybrid system containing domains and edges
            filename: Output YAML filename
        """
        nlp_data = {
            'problem_info': {
                'robot_name': (self.robot.model.name if hasattr(self.robot.model, 'name') 
                              else 'unknown'),
                'nq': self.robot.nq,
                'nv': self.robot.nv,
                'nj_act': self.robot.nj_act,
                'planar': self.robot.planar
            },
            'domains': {},
            'edges': {},
            'constraints_summary': {
                'total_constraints': 0,
                'equality_constraints': 0,
                'inequality_constraints': 0
            }
        }
        
        total_constraints = 0
        equality_constraints = 0
        inequality_constraints = 0
        
        # Export domain information
        for domain_name, domain in hybrid_system.domains.items():
            domain_data = {
                'name': domain_name,
                'num_nodes': domain.num_nodes,
                'contact_frames': domain.contact_frames,
                'force_dof': domain.force_dof,
                'constraints': [],
                'costs': []
            }
            
            # Collect all constraints for this domain
            for constraint in domain.constraints:
                lb, ub = constraint.get_bounds()
                lb_list = lb.tolist() if hasattr(lb, 'tolist') else lb
                ub_list = ub.tolist() if hasattr(ub, 'tolist') else ub
                
                constraint_info = OrderedDict()
                constraint_info['name'] = constraint.name
                constraint_info['type'] = constraint.get_constraint_type().value
                constraint_info['is_equality'] = constraint.is_equality
                constraint_info['active_nodes'] = self._get_constraint_active_nodes(domain, constraint)
                constraint_info['bounds'] = OrderedDict([
                    ('lower', lb_list),
                    ('upper', ub_list)
                ])
                domain_data['constraints'].append(constraint_info)
                
                # Count constraints
                if constraint.is_equality:
                    equality_constraints += 1
                else:
                    inequality_constraints += 1
                total_constraints += 1
            
            # Collect costs
            for cost in domain.costs:
                cost_info = OrderedDict()
                cost_info['name'] = cost.name
                cost_info['weight'] = cost.weight
                cost_info['active_nodes'] = self._get_cost_active_nodes(domain, cost)
                domain_data['costs'].append(cost_info)
            
            nlp_data['domains'][domain_name] = domain_data
        
        # Export edge information
        for edge_name, edge in hybrid_system.edges.items():
            edge_data = {
                'name': edge_name,
                'from_domain': edge.from_domain.name,
                'to_domain': edge.to_domain.name,
                'constraints': []
            }
            
            for constraint in edge.constraints:
                lb, ub = constraint.get_bounds()
                lb_list = lb.tolist() if hasattr(lb, 'tolist') else lb
                ub_list = ub.tolist() if hasattr(ub, 'tolist') else ub
                
                constraint_info = OrderedDict()
                constraint_info['name'] = constraint.name
                constraint_info['type'] = constraint.get_constraint_type().value
                constraint_info['is_equality'] = constraint.is_equality
                constraint_info['bounds'] = OrderedDict([
                    ('lower', lb_list),
                    ('upper', ub_list)
                ])
                edge_data['constraints'].append(constraint_info)
                
                # Count constraints
                if constraint.is_equality:
                    equality_constraints += 1
                else:
                    inequality_constraints += 1
                total_constraints += 1
            
            nlp_data['edges'][edge_name] = edge_data
        
        # Update summary
        nlp_data['constraints_summary'] = {
            'total_constraints': total_constraints,
            'equality_constraints': equality_constraints,
            'inequality_constraints': inequality_constraints
        }
        
        # Write to YAML file with flow style for arrays
        with open(filename, 'w') as f:
            yaml.dump(nlp_data, f, Dumper=SingleLineArrayDumper, indent=2, sort_keys=False)
        
        print(f"NLP exported to {filename}")
        print(f"Total constraints: {total_constraints}")
        print(f"Equality constraints: {equality_constraints}")
        print(f"Inequality constraints: {inequality_constraints}")
    
    def _get_constraint_active_nodes(self, domain, constraint) -> List[int]:
        """Get the list of nodes where a constraint is active."""
        active_nodes = []
        for node_idx in range(domain.num_nodes):
            if constraint in domain.get_constraints_for_node(node_idx):
                active_nodes.append(node_idx)
        return active_nodes
    
    def _get_cost_active_nodes(self, domain, cost) -> List[int]:
        """Get the list of nodes where a cost is active."""
        active_nodes = []
        for node_idx in range(domain.num_nodes):
            if cost in domain.get_costs_for_node(node_idx):
                active_nodes.append(node_idx)
        return active_nodes