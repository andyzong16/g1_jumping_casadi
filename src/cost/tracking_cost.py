
import os
from typing import Dict
from src.cost.cost import Cost
import numpy as np
import math
import casadi as ca
import yaml


class TrackingCost(Cost):
    """Tracks a reference trajectory's base and joints using Bezier
    interpolation from a solution YAML."""

    def __init__(self, name: str, domain: str, reference_yaml: str,
                 W: list, weight: float = 1.0,
                 index_key: Dict = None, parameters: Dict = None):
        """Initialize a TrackingCost object.

        Args:
            name: Cost name.
            domain: Domain name to extract from the YAML
                (e.g. "single_support").
            reference_yaml: Path to the multi-domain solution YAML.
            W: Diagonal weight vector of length (nq + nv).
            weight: Overall cost weight.
            index_key: Variable index dictionary from the domain.
            parameters: Optional extra parameters.
        """
        super().__init__(name=name,
                         weight=weight,
                         index_key=index_key,
                         parameters=parameters)

        self.domain = domain
        self.reference_yaml = reference_yaml
        self.W = np.diag(W)

        self.extract_bezier()
        self._binomial_coeffs = {}
        for d in range(self.degree + 1):
            self._binomial_coeffs[d] = np.array(
                [math.comb(d, i) for i in range(d + 1)],
            )

        self.requires_time = True

    def cost_function(self, x, u, S, t):
        """Compute the tracking cost."""
        x_des = self.bezier_interp(t)

        err = (x - x_des)

        return err.T @ self.W @ err

    def bezier_interp(self, t):
        """Evaluate the Bezier reference trajectory at time t.

        Args:
            t: Scalar time within the domain (0 to T).

        Returns:
            CasADi MX vector of desired state values.
        """
        tau = t / self.T

        coefs = self._binomial_coeffs[self.degree]
        i_vec = np.arange(self.degree + 1)

        tau_pow = tau ** i_vec
        one_minus_pow = (1 - tau) ** (self.degree - i_vec)
        weights = coefs * tau_pow * one_minus_pow

        bez_res = ca.MX.zeros(self.ctrl_pts.shape[0])
        for i in range(self.ctrl_pts.shape[0]):
            bez_res[i] = weights.T @ self.ctrl_pts[i]

        return bez_res

    def extract_bezier(self):
        """Load the reference YAML and build the Bezier control point
        matrix for the specified domain.

        Populates ``self.T``, ``self.degree``, and ``self.ctrl_pts``
        (shape ``[nq+nv, degree+1]``).
        """
        yaml_path = self.reference_yaml
        if not os.path.isfile(yaml_path):
            yaml_path = os.path.join("results", "human_data", yaml_path)
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)

        domain_data = data[self.domain]

        self.T = domain_data['T'][0]
        self.degree = domain_data['spline_order']

        joint_order = domain_data['joint_order']
        bezier_coeffs = domain_data['bezier_coeffs']

        joint_coeffs = bezier_coeffs.get('joints', {})
        joint_vel_coeffs = bezier_coeffs.get('joint_vels', {})
        frames = bezier_coeffs.get('frames', {})
        frame_vels = bezier_coeffs.get('frame_vels', {})

        # Find the base frame (first frame with quaternion keys)
        base_frame_coeffs = {}
        base_frame_vel_coeffs = {}
        for fname, fdata in frames.items():
            if 'quat_x' in fdata:
                base_frame_coeffs = fdata
                base_frame_vel_coeffs = frame_vels.get(fname, {})
                break

        # Derive state dimensions from index_key
        nq = self.index_key["q"][1] - self.index_key["q"][0]
        nv = self.index_key["v"][1] - self.index_key["v"][0]
        state_size = nq + nv
        n_coeffs = self.degree + 1

        self.ctrl_pts = np.zeros((state_size, n_coeffs))

        # --- Position part (q) ---
        # Base position: q[0:3] = [x, y, z]
        for idx, key in enumerate(["pos_x", "pos_y", "pos_z"]):
            if key in base_frame_coeffs:
                self.ctrl_pts[idx, :] = base_frame_coeffs[key]

        # Base quaternion: q[3:7] = [qx, qy, qz, qw]
        for idx, key in enumerate(["quat_x", "quat_y", "quat_z", "quat_w"]):
            if key in base_frame_coeffs:
                self.ctrl_pts[3 + idx, :] = base_frame_coeffs[key]

        # Actuated joints: q[7:7+nj]
        for idx, jname in enumerate(joint_order):
            if jname in joint_coeffs:
                self.ctrl_pts[7 + idx, :] = joint_coeffs[jname]

        # --- Velocity part (v) ---
        # Base linear velocity: v[0:3] = [vx, vy, vz]
        for idx, key in enumerate(["pos_x", "pos_y", "pos_z"]):
            if key in base_frame_vel_coeffs:
                self.ctrl_pts[nq + idx, :] = base_frame_vel_coeffs[key]

        # Base angular velocity: v[3:6] = [wx, wy, wz]
        for idx, key in enumerate(["ori_x", "ori_y", "ori_z"]):
            if key in base_frame_vel_coeffs:
                self.ctrl_pts[nq + 3 + idx, :] = base_frame_vel_coeffs[key]

        # Actuated joint velocities: v[6:6+nj]
        for idx, jname in enumerate(joint_order):
            if jname in joint_vel_coeffs:
                self.ctrl_pts[nq + 6 + idx, :] = joint_vel_coeffs[jname]
