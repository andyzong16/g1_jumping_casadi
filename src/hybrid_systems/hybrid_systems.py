from typing import Dict, List, Optional, Tuple, Callable, Union
from dataclasses import dataclass, field
import re
import numpy as np
from src.constraints import (
    Constraint, ConstraintType
)
from src.cost.cost import Cost
from src.robot import Robot
import yaml

@dataclass
class Domain:
    """Domain class representing a continuous dynamics phase."""
    name: str
    num_nodes: int
    robot: Robot
    constraints: List[Constraint] = field(default_factory=list)
    costs: List[Cost] = field(default_factory=list)
    parameters: Dict = field(default_factory=dict)
    contact_frames: List[str] = field(default_factory=list)
    contact_bodies: List[str] = field(default_factory=list)
    active_node_constraints: Dict[int, List[Constraint]] = field(
        default_factory=dict
    )
    active_node_costs: Dict[int, List[Cost]] = field(
        default_factory=dict
    )
    x_guess: np.array = None
    force_dof: int = 3

    def __post_init__(self):
        """Initialize the variable index dictionary after object creation."""
        self.aux_index = 0

        try:
            self.index_key = self.generate_variable_idx_dict(None)
        except Exception as e:
            print(f"Warning: Could not generate variable index dictionary: {e}")
            self.index_key = {}

        if self.robot.planar:
            self.force_dof = 2


    def generate_variable_idx_dict(self, auxiliary_variables: Dict[str, int] | None = None):
        """Generate a dictionary of variable indices for the domain.
        auxiliary_variables: dict with the name and the length of the variable
        """
        # grab the size of q,v, u, if there's contact frame then "frame_name_1", 
        # "frame_name_2", etc.
        # store the start and end+1 index of each variable in the variable_idx_dict; 
        # so you can access the variable via x[variable_idx_dict["q"][0]:
        # variable_idx_dict["q"][1]]
        index_key = {}
        index_key["q"] = (0, self.robot.nq)
        index_key["v"] = (self.robot.nq, self.robot.nq + self.robot.nv)
        index_key["u"] = (0, self.robot.nj_act)
        input_idx = self.robot.nj_act
        for frame_name in self.contact_frames:
            index_key[frame_name] = (input_idx,input_idx + self.force_dof)
            input_idx += self.force_dof

        if auxiliary_variables is not None:
            self.aux_index = 0
            for name, length in auxiliary_variables.items():
                index_key[name] = (self.aux_index, self.aux_index + length)
                self.aux_index += length

        return index_key

    def print_variable_idx_dict(self):
        """Print a pretty table showing the variable index dictionary."""
        if not hasattr(self, 'robot'):
            print("Error: Domain does not have a robot attribute.")
            return
        
        if not hasattr(self, 'index_key') or not self.index_key:
            print("Error: Variable index dictionary not initialized.")
            return
        
        print(f"\n{'='*70}")
        print(f"Variable Index Dictionary for Domain: {self.name}")
        print(f"{'='*70}")
        
        # Create table header
        print(f"{'Variable':<15} {'Start Index':<12} {'End Index':<12} "
              f"{'Size':<8} {'Description':<20}")
        print("-" * 70)
        
        # Print each variable
        for var_name, (start_idx, end_idx) in self.index_key.items():
            size = end_idx - start_idx
            description = self._get_variable_description(var_name)
            print(f"{var_name:<15} {start_idx:<12} {end_idx:<12} "
                  f"{size:<8} {description:<20}")
        
        print("-" * 70)
        total_size = sum(end - start for start, end in 
                        self.index_key.values())
        print(f"Total Variables: {len(self.index_key)}")
        print(f"Total Size: {total_size}")
        print(f"{'='*70}\n")
    
    def _get_variable_description(self, var_name: str) -> str:
        """Get a description for a variable name."""
        descriptions = {
            "q": "Position",
            "v": "Velocity", 
            "u": "Control Input"
        }
        if var_name in descriptions:
            return descriptions[var_name]
        elif var_name in self.contact_frames:
            return "Contact Frame"
        else:
            return "Unknown"

    def add_constraint(self, constraint: Constraint,
                       node_indices: Union[List[int], None, str] = None):
        """Add a constraint to this domain.
        
        Args:
            constraint: The constraint to add
            node_indices: List of node indices where this constraint applies.
                         If None or "all", applies to all nodes in the domain.
                         If "last", applies only to the last node (index num_nodes-1).
        """
        # If node_indices is None or "all", apply to all nodes
        if node_indices is None or node_indices == "all":
            node_indices = list(range(self.num_nodes))
        elif node_indices == "last":
            # Apply only to the last node
            node_indices = [self.num_nodes - 1]
        elif isinstance(node_indices, str):
            # Handle other string cases (like "first", "middle", etc.)
            if node_indices == "first":
                node_indices = [0]
            elif node_indices == "middle":
                middle_idx = self.num_nodes // 2
                node_indices = [middle_idx]
            else:
                raise ValueError(f"Unknown node specification: {node_indices}. "
                               f"Use 'all', 'first', 'last', 'middle', or a list of indices.")
        
        # Validate that constraint nodes are within domain bounds
        if max(node_indices) >= self.num_nodes:
            raise ValueError(
                f"Constraint node indices exceed domain size "
                f"({self.num_nodes})"
            )
        self.constraints.append(constraint)
        # Register constraint in active_node_constraints for each node
        for idx in node_indices:
            if idx not in self.active_node_constraints:
                self.active_node_constraints[idx] = []
            self.active_node_constraints[idx].append(constraint)
    
    def get_constraints_for_node(self, node_idx: int) -> List[Constraint]:
        """Get all constraints that apply to a specific node."""
        return self.active_node_constraints.get(node_idx, [])
    
    def get_constraints_by_type(
        self, constraint_type: ConstraintType
    ) -> List[Constraint]:
        """Get all constraints of a specific type."""
        return [
            c for c in self.constraints 
            if c.constraint_type == constraint_type
        ]
    
    def get_constraint_by_name(self, name: str) -> Optional[Constraint]:
        """Get a constraint by its name."""
        for constraint in self.constraints:
            if constraint.name == name:
                return constraint
        return None
    
    def get_constraints_by_name_pattern(
        self, pattern: str
    ) -> List[Constraint]:
        """Get all constraints whose names match a pattern."""
        return [c for c in self.constraints if re.search(pattern, c.name)]
    
    def print_constraints_table(self):
        """Print a pretty table showing all constraints and their active nodes."""
        if not self.constraints:
            print(f"Domain '{self.name}' has no constraints.")
            return
        
        print(f"\n{'='*60}")
        print(f"Constraints for Domain: {self.name}")
        print(f"Total Nodes: {self.num_nodes}")
        print(f"{'='*60}")
        
        # Create table header
        print(f"{'Constraint Name':<25} {'Type':<12} {'Active Nodes':<20}")
        print("-" * 60)
        
        # Sort constraints by name for consistent output
        sorted_constraints = sorted(self.constraints, key=lambda x: x.name)
        
        for constraint in sorted_constraints:
            # Find which nodes this constraint is active on
            active_nodes = []
            for node_idx in range(self.num_nodes):
                if constraint in self.active_node_constraints.get(node_idx, []):
                    active_nodes.append(node_idx)
            
            # Format active nodes as a string
            if len(active_nodes) == self.num_nodes:
                active_nodes_str = "all nodes"
            elif len(active_nodes) == 1:
                if active_nodes[0] == 0:
                    active_nodes_str = "first node"
                elif active_nodes[0] == self.num_nodes - 1:
                    active_nodes_str = "last node"
                elif active_nodes[0] == self.num_nodes // 2:
                    active_nodes_str = "middle node"
                else:
                    active_nodes_str = f"node {active_nodes[0]}"
            elif len(active_nodes) <= 10:
                active_nodes_str = str(active_nodes)
            else:
                # For many nodes, show first few and count
                active_nodes_str = (f"{active_nodes[:5]}... "
                                  f"(+{len(active_nodes)-5} more)")
            
            # Print constraint info
            print(f"{constraint.name:<25} "
                  f"{constraint.constraint_type.value:<12} "
                  f"{active_nodes_str:<20}")
        
        print("-" * 60)
        print(f"Total Constraints: {len(self.constraints)}")
        print(f"{'='*60}\n")

    def add_cost(self, cost: Cost,
                node_indices: Union[List[int], None, str] = None):
        """Add a cost to this domain.
        
        Args:
            cost: The cost to add
            node_indices: List of node indices where this cost applies.
                        If None or "all", applies to all nodes in the domain.
                        If "last", applies only to the last node (index num_nodes-1).
        """
        # If node_indices is None or "all", apply to all nodes
        if node_indices is None or node_indices == "all":
            node_indices = list(range(self.num_nodes))
        elif node_indices == "last":
            # Apply only to the last node
            node_indices = [self.num_nodes - 1]
        elif isinstance(node_indices, str):
            # Handle other string cases (like "first", "middle", etc.)
            if node_indices == "first":
                node_indices = [0]
            elif node_indices == "middle":
                middle_idx = self.num_nodes // 2
                node_indices = [middle_idx]
            else:
                raise ValueError(f"Unknown node specification: {node_indices}. "
                               f"Use 'all', 'first', 'last', 'middle', or a list of indices.")
        
        # Validate that cost nodes are within domain bounds
        if max(node_indices) >= self.num_nodes:
            raise ValueError(
                f"Cost node indices exceed domain size "
                f"({self.num_nodes})"
            )
        self.costs.append(cost)
        # Register cost in active_node_costs for each node
        for idx in node_indices:
            if idx not in self.active_node_costs:
                self.active_node_costs[idx] = []
            self.active_node_costs[idx].append(cost)
    
    def get_costs_for_node(self, node_idx: int) -> List[Cost]:
        """Get all costs that apply to a specific node."""
        return self.active_node_costs.get(node_idx, [])
    
    def get_cost_by_name(self, name: str) -> Optional[Cost]:
        """Get a cost by its name."""
        for cost in self.costs:
            if cost.name == name:
                return cost
        return None
    
    def get_costs_by_name_pattern(self, pattern: str) -> List[Cost]:
        """Get all costs whose names match a pattern."""
        return [c for c in self.costs if re.search(pattern, c.name)]
    
    def print_costs_table(self):
        """Print a pretty table showing all costs and their active nodes."""
        if not self.costs:
            print(f"Domain '{self.name}' has no costs.")
            return
        
        print(f"\n{'='*60}")
        print(f"Costs for Domain: {self.name}")
        print(f"Total Nodes: {self.num_nodes}")
        print(f"{'='*60}")
        
        # Create table header
        print(f"{'Cost Name':<25} {'Type':<12} {'Weight':<10} {'Active Nodes':<20}")
        print("-" * 60)
        
        # Sort costs by name for consistent output
        sorted_costs = sorted(self.costs, key=lambda x: x.name)
        
        for cost in sorted_costs:
            # Find which nodes this cost is active on
            active_nodes = []
            for node_idx in range(self.num_nodes):
                if cost in self.active_node_costs.get(node_idx, []):
                    active_nodes.append(node_idx)
            
            # Format active nodes as a string
            if len(active_nodes) == self.num_nodes:
                active_nodes_str = "all nodes"
            elif len(active_nodes) == 1:
                if active_nodes[0] == 0:
                    active_nodes_str = "first node"
                elif active_nodes[0] == self.num_nodes - 1:
                    active_nodes_str = "last node"
                elif active_nodes[0] == self.num_nodes // 2:
                    active_nodes_str = "middle node"
                else:
                    active_nodes_str = f"node {active_nodes[0]}"
            elif len(active_nodes) <= 10:
                active_nodes_str = str(active_nodes)
            else:
                # For many nodes, show first few and count
                active_nodes_str = (f"{active_nodes[:5]}... "
                                  f"(+{len(active_nodes)-5} more)")
            
            # Print cost info
            print(f"{cost.name:<25} "
                  f"{cost.weight:<10.2f} "
                  f"{active_nodes_str:<20}")
        
        print("-" * 60)
        print(f"Total Costs: {len(self.costs)}")
        print(f"{'='*60}\n")


@dataclass
class Edge:
    """Represents a discrete transition between domains."""
    name: str
    from_domain: Domain
    to_domain: Domain
    constraints: List[Constraint] = field(default_factory=list)
    guard_condition: Optional[Callable] = None
    parameters: Dict = field(default_factory=dict)
    relabel_matrix: Optional[np.ndarray] = None
    # this should have a relabel matrix, a 

    def add_constraint(self, constraint: Constraint):
        """Add a constraint to this domain."""
        self.constraints.append(constraint)
    


class HybridSystem:
    """Manages the complete hybrid system with domains and edges."""
    
    def __init__(self):
        self.domains: Dict[str, Domain] = {}
        self.edges: Dict[str, Edge] = {}
        # Order of domains in trajectory
        self.domain_sequence: List[str] = []
        
    def add_domain(self, domain: Domain):
        """Add a domain to the hybrid system."""
        self.domains[domain.name] = domain
    
    def add_edge(self, edge: Edge):
        """Add an edge to the hybrid system."""
        self.edges[edge.name] = edge
    
    def set_domain_sequence(self, sequence: List[str]):
        """Set the sequence of domains for the trajectory."""
        for domain_name in sequence:
            if domain_name not in self.domains:
                raise ValueError(
                    f"Domain '{domain_name}' not found in sequence"
                )
        self.domain_sequence = sequence
    
    def get_total_nodes(self) -> int:
        """Get total number of nodes across all domains in sequence."""
        return sum(
            self.domains[name].num_nodes for name in self.domain_sequence
        )
    
    def get_domain_node_ranges(self) -> Dict[str, Tuple[int, int]]:
        """Get the node range (start, end) for each domain in sequence."""
        ranges = {}
        current_node = 0
        
        for domain_name in self.domain_sequence:
            domain = self.domains[domain_name]
            start_node = current_node
            end_node = current_node + domain.num_nodes
            ranges[domain_name] = (start_node, end_node)
            current_node = end_node
            
        return ranges
    
    def get_constraints_for_global_node(
        self, global_node_idx: int
    ) -> List[Constraint]:
        """Get all constraints for a global node index across the sequence."""
        current_node = 0
        
        for domain_name in self.domain_sequence:
            domain = self.domains[domain_name]
            start_node = current_node
            end_node = current_node + domain.num_nodes
            
            if start_node <= global_node_idx < end_node:
                local_node_idx = global_node_idx - start_node
                return domain.get_constraints_for_node(local_node_idx)
            
            current_node = end_node
        
        return []  # Node not found in any domain
    
    def get_constraint_by_name(self, name: str) -> Optional[Constraint]:
        """Get a constraint by name across all domains."""
        for domain in self.domains.values():
            constraint = domain.get_constraint_by_name(name)
            if constraint is not None:
                return constraint
        return None
    
    def get_constraints_by_name_pattern(
        self, pattern: str
    ) -> List[Constraint]:
        """Get constraints matching pattern across all domains."""
        constraints = []
        for domain in self.domains.values():
            constraints.extend(
                domain.get_constraints_by_name_pattern(pattern)
            )
        return constraints

    def print_domain_and_edges(self):
        """Display the hybrid system structure in a readable format."""
        print(f"\n{'='*60}")
        print("Hybrid System Structure")
        print(f"{'='*60}")
        
        # Print domains
        print("\nDomains:")
        print(f"{'Name':<20} {'Nodes':<10} {'Contact Frames':<30}")
        print("-" * 60)
        for name, domain in self.domains.items():
            frames_str = ', '.join(domain.contact_frames)
            if len(frames_str) > 28:
                frames_str = frames_str[:25] + "..."
            print(f"{name:<20} {domain.num_nodes:<10} {frames_str:<30}")
        
        # Print edges
        if self.edges:
            print(f"\n{'Edges:'}")
            print(f"{'Name':<20} {'Transition':<40}")
            print("-" * 60)
            for name, edge in self.edges.items():
                if hasattr(edge, 'from_domain') and hasattr(edge, 'to_domain'):
                    transition = f"{edge.from_domain.name} → {edge.to_domain.name}"
                    print(f"{name:<20} {transition:<40}")
        
        # Print domain sequence
        print(f"\n{'Domain Sequence:'}")
        print("-" * 60)
        if self.domain_sequence:
            sequence = " → ".join(self.domain_sequence)
            print(sequence)
        else:
            print("No sequence defined")
        
        print(f"{'='*60}\n")

