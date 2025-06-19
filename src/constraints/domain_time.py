from src.constraints.constraints import AuxiliaryConstraint


class DomainTimeConstraint(AuxiliaryConstraint):
    """Domain time constraint."""

    def __init__(self, name: str, min_time, max_time, index_key):
        """Initialize domain time constraint."""
        super().__init__(name=name,
                         is_equality=False,
                         lb=min_time,
                         ub=max_time,
                         index_key=index_key)

    def constraint_function(self, S):
        """Constraint the domain time which is assumed to be named `T`."""
        return S[self.index_key["T"][0]:self.index_key["T"][1]]