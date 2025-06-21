"""
Constraint classes for hybrid trajectory optimization.
"""

from .base import (
    Constraint,
    ConstraintType,
    StateConstraint,
    InputConstraint,
    AuxiliaryConstraint,
)
from .state import *
from .input import *
from .dynamics import *
from .auxiliary import *
from .registry import CONSTRAINT_FACTORY_MAP

__all__ = [
    "Constraint",
    "ConstraintType",
    "StateConstraint",
    "InputConstraint",
    "AuxiliaryConstraint",
    "BaseLimitConstraints",
    "FixedStateConstraint",
    "FrameOrientationConstraint",
    "HolonomicConstraint",
    "JointLimitConstraints",
    "SwingTrajectoryConstraint",
    "UnilateralConstraint",
    "VelocityLimitConstraint",
    "ContactForceLimitConstraint",
    "FrictionConeConstraint",
    "TorqueLimitConstraint",
    "DynamicsConstraint",
    "DiscreteMap",
    "DomainTimeConstraint",
    "CONSTRAINT_FACTORY_MAP",
]
