"""
Average velocity constraint for trajectory optimization.

Constrains the average velocity over the entire trajectory to match
a target value. The average velocity is computed as:
    velocity = displacement / total_time
where:
    displacement = frame_position(last_node) - frame_position(first_node)
    total_time = sum of all domain times
"""

from typing import Dict, List, Optional
import numpy as np
import casadi as ca
import pinocchio.casadi as cpin
import pinocchio as pin
from src.constraints.base import AuxiliaryConstraint
from src.robot import Robot


class AverageVelocityConstraint(AuxiliaryConstraint):
    """
    Constrains the average velocity of a frame over the entire trajectory.

    This constraint computes:
        avg_velocity = (frame_pos_end - frame_pos_start) / total_time

    and enforces that it equals (or is bounded by) the target velocity.

    Requires cross-domain data from the optimizer:
        - args[0]: State at first node of first domain (for initial position)
        - args[1]: Total time (sum of all domain times as CasADi expression)
    """

    def __init__(
        self,
        name: str,
        robot: Robot,
        frame: str,
        index_key: Dict,
        axes: List[int] = None,
        lb: np.ndarray = None,
        ub: np.ndarray = None,
        target_velocity: np.ndarray = None,
        tolerance: float = None,
        parameters: Optional[Dict] = None
    ):
        """
        Initialize average velocity constraint.

        Args:
            name: Constraint name.
            robot: Robot object.
            frame: Frame name to track position.
            index_key: Dictionary mapping variable names to indices.
            axes: List of axes to constrain (0=x, 1=y, 2=z). Default [0].
            lb: Lower bound for average velocity (for inequality).
            ub: Upper bound for average velocity (for inequality).
            target_velocity: Target velocity (for equality constraint).
            tolerance: If provided with target_velocity, creates inequality
                       with bounds [target - tolerance, target + tolerance].
            parameters: Additional parameters.
        """
        self.robot = robot
        self.frame = frame
        self.axes = axes if axes is not None else [0]

        # Determine bounds
        if target_velocity is not None:
            target = np.array(target_velocity)
            if tolerance is not None:
                lb = target - tolerance
                ub = target + tolerance
                is_equality = False
            else:
                lb = target
                ub = target
                is_equality = True
        else:
            is_equality = False
            if lb is None and ub is None:
                raise ValueError(
                    "Must specify either target_velocity or lb/ub bounds"
                )

        super().__init__(
            name=name,
            is_equality=is_equality,
            lb=lb,
            ub=ub,
            index_key=index_key,
            parameters=parameters or {}
        )

        self._build_casadi_function()

    def _build_casadi_function(self):
        """Build CasADi function for frame position computation."""
        # nq = self.robot.model.nq
        # q = ca.SX.sym("q", nq)
        #
        # frame_id = self.robot.get_frame_id(self.frame)
        #
        # # Forward kinematics
        # cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q)
        # cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)
        #
        # frame_pos = self.robot.cdata.oMf[frame_id].translation
        # active_pos = frame_pos[self.axes]
        #
        # self.frame_position_func = ca.Function(
        #     self.name + "_frame_pos",
        #     [q], [active_pos],
        #     ["q"], ["position"]
        # )

        nq = self.robot.model.nq
        nv = self.robot.model.nv
        q = ca.SX.sym("q", nq)
        v = ca.SX.sym("v", nv)

        # Compute velocities in local world aligned frame
        frame_id = self.robot.get_frame_id(self.frame)
        cpin.forwardKinematics(self.robot.cmodel, self.robot.cdata, q, v)
        cpin.framesForwardKinematics(self.robot.cmodel, self.robot.cdata, q)
        frame_vel = cpin.getFrameVelocity(
            self.robot.cmodel, self.robot.cdata, frame_id, pin.LOCAL_WORLD_ALIGNED  # pin.LOCAL_WORLD_ALIGNED #pin.WORLD #LOCAL_WORLD_ALIGNED
        )
        frame_v = frame_vel.linear[self.axes]

        self.frame_vel_func = ca.Function(
            self.name + "_vel",
            [q, v], [frame_v],
            ["q", "v"], ["frame_v"]
        )

        return v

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
            # "initial_state": True,  # Need state from first node of first domain
            "all_velocities": True,
            # "total_time": True      # Need sum of all domain times
        }

    def constraint_function(self, x, u, S, i, *args):
        """
        Evaluate the average velocity constraint.

        Args:
            x: Current state (at last node of final domain).
            u: Current input (unused).
            S: Auxiliary variables for this domain (unused).
            i: Node index (unused, always last node).
            *args: Cross-domain data:
                args[0]: State at first node of first domain.
                args[1]: Total time (CasADi expression).

        Returns:
            Constraint value: average_velocity for specified axes.
        """
        if len(args) < 2:
            raise ValueError(
                "AverageVelocityConstraint requires cross-domain data: "
                "(initial_state, total_time)"
            )

        # x_initial = args[0]
        # total_time = args[0]
        all_velocities = args[1::2]
        all_config = args[::2]

        # Get configuration from states
        # q_start = x_initial[self.index_key["q"][0]:self.index_key["q"][1]]
        # q_end = x[self.index_key["q"][0]:self.index_key["q"][1]]

        # Compute velocities in local world aligned frame
        v_list = []
        for i in range(len(all_config)):
            v = self.frame_vel_func(all_config[i], all_velocities[i])
            v_list.append(v)

        all_vel_stacked = ca.vertcat(*v_list)

        vel_mean = ca.sum(all_vel_stacked) / len(all_velocities)

        return vel_mean

        # Compute positions
        # pos_start = self.frame_position_func(q_start)
        # pos_end = self.frame_position_func(q_end)

        # Compute displacement and average velocity
        # displacement = pos_end - pos_start
        # avg_velocity = displacement / ca.fmax(total_time, 1e-8)

        # return avg_velocity
