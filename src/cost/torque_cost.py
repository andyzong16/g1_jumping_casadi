from typing import Dict
import numpy as np
from src.cost.cost import Cost


class TorqueCost(Cost):
    """Cost that penalizes torque usage with a quadratic cost."""
    
    def __init__(self, name: str, weight: float = 1.0,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize torque cost.
        
        Args:
            name: Name of the cost
            weight: Weight of the cost in the optimization
            index_key: Dictionary mapping variable names to their indices
            parameters: Additional parameters (optional)
                - R: Weight matrix for quadratic cost. If not provided,
                     uses identity matrix
        """
        super().__init__(name, weight, index_key, parameters)
        
        # Get the weight matrix R from parameters or use identity
        if parameters and "R" in parameters:
            self.R = parameters["R"]
        else:
            # Default to identity matrix if no R matrix provided
            self.R = np.eye(self.index_key["u"][1] - self.index_key["u"][0])
    
    def cost_function(self, x, u, S):
        """Compute quadratic cost on torque inputs.
        
        Args:
            x: State vector (not used)
            u: Control input vector (torques)
            S: Auxiliary variables (not used)
            
        Returns:
            Quadratic cost: u^T R u
        """
        tau = u[self.index_key["u"][0]:self.index_key["u"][1]]
        return tau.T @ self.R @ tau
