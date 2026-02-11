import numpy as np
import inspect
import functools
from typing import Dict, Callable

from .torque_cost import TorqueCost
from .configuration_cost import ConfigurationCost
from .tracking_cost import TrackingCost
from .velocity_cost import VelocityCost
from .force_cost import ForceCost
from .cost_of_transport import CostOfTransport
from .CM import CentroidalMomentum

# --- Generic Cost Factory ---

def _create_generic_cost(cost_class: type, robot, config: Dict, domain, **kwargs):
    """Generic factory for creating costs using introspection."""
    sig = inspect.signature(cost_class.__init__)
    params = sig.parameters

    creation_kwargs = {}
    
    context_args = {
        'robot': robot,
        'domain': domain,
        'config': config,
        'name': config.get('name'),
        'weight': config.get('weight', 1.0),
        'index_key': domain.index_key,
        'frames': domain.contact_frames,
        **kwargs
    }
    
    # Populate kwargs from the context and the config file
    for param_name, param in params.items():
        if param_name in ('self', 'kwargs'):
            continue
        
        if param_name in context_args:
            creation_kwargs[param_name] = context_args[param_name]
        elif param_name in config:
            creation_kwargs[param_name] = config[param_name]

    return cost_class(**creation_kwargs)

# --- Specialized Cost Factories ---

def _create_configuration_cost(robot, config: Dict, domain, x0, reference, **kwargs):
    """Create configuration cost."""
    if reference and 'configuration' in reference:
        q_ref = np.array(reference['configuration'])
    else:
        q_ref = x0[:robot.nq]
    
    return ConfigurationCost(
        name=config['name'],
        weight=config.get('weight', 1.0),
        q_goal=q_ref,
        index_key=domain.index_key
    )

def _create_cost_of_transport(robot, config: Dict, domain, **kwargs):
    """Create cost of transport cost."""
    movement_frame = config.get('movement_frame', 'base_link')
    local_movement_dir = config.get('local_movement_dir', 'x')
    
    return CostOfTransport(
        name=config['name'],
        robot=robot,
        movement_frame=movement_frame,
        local_movement_dir=local_movement_dir,
        weight=config.get('weight', 1.0),
        index_key=domain.index_key
    )

def _create_tracking_cost(robot, config: Dict, domain, **kwargs):
    """Create tracking cost."""
    W = config.get('W', [])
    reference_yaml = config.get('reference_yaml', None)
    domain_name = domain.name

    return TrackingCost(
        name=config['name'],
        domain=domain_name,
        reference_yaml=reference_yaml,
        W=W,
        weight=config.get('weight', 1.0),
        index_key=domain.index_key,
    )

# --- The Main Factory Map ---

COST_FACTORY_MAP: Dict[str, Callable] = {
    "configuration_cost": _create_configuration_cost,
    "cost_of_transport": _create_cost_of_transport,
    "tracking_cost": _create_tracking_cost,

    # Costs that can use the generic factory
    "torque_cost": functools.partial(_create_generic_cost, cost_class=TorqueCost),
    "velocity_cost": functools.partial(_create_generic_cost, cost_class=VelocityCost),
    "force_cost": functools.partial(_create_generic_cost, cost_class=ForceCost),
    "centroidal_momentum": functools.partial(_create_generic_cost, cost_class=CentroidalMomentum),
} 