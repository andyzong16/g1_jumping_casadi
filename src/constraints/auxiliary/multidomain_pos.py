from typing import List

import numpy as np

from src.constraints import AuxiliaryConstraint


class MultidomainPosition(AuxiliaryConstraint):
    def __init__(self,
                 name: str,
                 robot: Robot,
                 frame: str,
                 end_reference: float,
                 axes: List[int],
                 lb: np.ndarray,
                 ub: np.ndarray,
                 domain):
        pass

    def requires_cross_domain_data(self) -> bool:
        """Signal that this constraint needs cross-domain data."""
        return True

    def get_cross_domain_requirements(self) -> Dict:
        """
        Return description of required cross-domain data.

        Returns:
            Dictionary specifying what cross-domain data is needed.
        """
        return {
            "initial_state": True,  # Need state from first node of first domain
        }