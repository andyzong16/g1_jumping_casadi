from typing import Dict
from abc import ABC, abstractmethod


class Cost(ABC):
    """Abstract base class for costs."""
    
    def __init__(self, name: str, weight: float = 1.0,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize cost with name and parameters."""
        self.name = name
        self.weight = weight
        self.parameters = parameters or {}
        self.index_key = index_key
    
    @abstractmethod
    def cost_function(self, *args):
        """Cost function to be implemented by subclasses."""
        pass

    def evaluate(self, *args):
        """Evaluate the cost with weight."""
        return self.weight * self.cost_function(*args)


