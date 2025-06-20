from typing import Dict
import numpy as np

from src.constraints.constraints import InputConstraint


class ContactForceLimitConstraint(InputConstraint):
    """Contact force limit constraint."""

    def __init__(self, name: str, contact_frame: str, lb: np.array, 
                 ub: np.array, index_key: Dict):
        """Initialize the constraint.
        
        Args:
            name: Constraint name
            contact_frame: Name of the contact frame (e.g., "right_toe")
            lb: Lower bounds for contact forces [fx, fy, fz]
            ub: Upper bounds for contact forces [fx, fy, fz]
            index_key: Variable index dictionary from domain
        """
        super().__init__(name=name,
                         is_equality=False,
                         lb=lb,
                         ub=ub,
                         index_key=index_key)
        self.contact_frame = contact_frame

    def constraint_function(self, u):
        """Return the contact forces to be bounded."""
        # Contact forces are stored in the input vector after torques
        # The index_key contains the frame name with start and end indices
        start_idx = self.index_key[self.contact_frame][0]
        end_idx = self.index_key[self.contact_frame][1]
        return u[start_idx:end_idx] 