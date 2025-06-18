from typing import Dict, List, Optional, Tuple, Callable, Union
from dataclasses import dataclass, field
import re
from src.constraints.constraints import (
    Constraint, ConstraintType
)


@dataclass
class Domain:
    """Domain class representing a continuous dynamics phase."""
    name: str
    num_nodes: int
    constraints: List[Constraint] = field(default_factory=list)
    parameters: Dict = field(default_factory=dict)
    active_node_constraints: Dict[int, List[Constraint]] = field(
        default_factory=dict
    )
    
    def add_constraint(self, constraint: Constraint,
                       node_indices: Union[List[int], None, str] = None):
        """Add a constraint to this domain.
        
        Args:
            constraint: The constraint to add
            node_indices: List of node indices where this constraint applies.
                         If None or "all", applies to all nodes in the domain.
        """
        # If node_indices is None or "all", apply to all nodes
        if node_indices is None or node_indices == "all":
            node_indices = list(range(self.num_nodes))
        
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


@dataclass
class Edge:
    """Represents a discrete transition between domains."""
    name: str
    from_domain: str
    to_domain: str
    transition_function: Callable
    guard_condition: Optional[Callable] = None
    parameters: Dict = field(default_factory=dict)


class HybridSystem:
    """Manages the complete hybrid system with domains and edges."""
    
    def __init__(self):
        self.domains: Dict[str, Domain] = {}
        self.edges: List[Edge] = []
        # Order of domains in trajectory
        self.domain_sequence: List[str] = []
        
    def add_domain(self, domain: Domain):
        """Add a domain to the hybrid system."""
        self.domains[domain.name] = domain
    
    def add_edge(self, edge: Edge):
        """Add an edge connecting domains."""
        if edge.from_domain not in self.domains:
            raise ValueError(f"From domain '{edge.from_domain}' not found")
        if edge.to_domain not in self.domains:
            raise ValueError(f"To domain '{edge.to_domain}' not found")
        self.edges.append(edge)
    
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

