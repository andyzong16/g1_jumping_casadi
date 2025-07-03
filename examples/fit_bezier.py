#!/usr/bin/env python3
"""Fit Bezier coefficients to virtual constraints evaluated from q and v trajectories."""

import os
import numpy as np
import yaml
import argparse
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
import pinocchio as pin

from src.g1_robot import G1Robot
from src.utils.math import matrix_to_rpy_numeric


def bezier_basis(n, t):
    """Compute Bezier basis of degree n at scalar t."""
    return np.array([
        np.math.comb(n, i) * (t ** i) * ((1 - t) ** (n - i)) for i in range(n + 1)
    ])


def fit_bezier_to_trajectory(traj, times, degree):
    """Fit 1D Bezier curve to a trajectory using least squares."""
    B = np.array([bezier_basis(degree, t / times[-1]) for t in times])
    coeffs, *_ = np.linalg.lstsq(B, traj, rcond=None)
    return coeffs


def load_yaml_solution(yaml_path):
    with open(yaml_path, 'r') as file:
        data = yaml.safe_load(file)
    return data['q'], data['v'], data['T'][0]


def evaluate_constraint(robot, q, v, specs):
    pin.forwardKinematics(robot.model, robot.data, q, v)
    pin.framesForwardKinematics(robot.model, robot.data, q)

    values = []
    for spec in specs:
        if spec["type"] == "joint":
            indices = spec["indices"]
            values.extend(q[robot.FLOATING_POS + np.array(indices)])
        elif spec["type"] == "com_pos":
            pin.centerOfMass(robot.model, robot.data, q, v)
            com = robot.data.com[0][spec.get("axes", [0, 1, 2])]
            values.extend(com)
        elif spec["type"] == "ee_pos":
            frame = spec["frame"]
            frame_id = robot.get_frame_id(frame)
            pos = robot.data.oMf[frame_id].translation[spec.get("axes", [0, 1, 2])]
            values.extend(pos)
        elif spec["type"] == "ee_ori":
            frame = spec["frame"]
            frame_id = robot.get_frame_id(frame)
            rot = robot.data.oMf[frame_id].rotation
            rpy = matrix_to_rpy_numeric(rot)
            values.extend(rpy[spec.get("axes", [0, 1, 2])])
    return np.array(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--yaml-path', required=True)
    parser.add_argument('--output-path', default='fitted_bezier_coeffs.yaml')
    parser.add_argument('--plot', default=True, action='store_true')
    args = parser.parse_args()

    # Load robot
    urdf_path = os.environ["AMBER_TRAJ_OPT"] + "/rsc/g1/g1_21j.urdf"
    mesh_dir = os.environ["AMBER_TRAJ_OPT"] + "/rsc/g1"
    robot = G1Robot(urdf_path, mesh_dir)

    # Hardcoded constraint specs
    constraint_specs = [
        {"type": "com_pos", "axes": [0, 1, 2]},
        {"type": "ee_ori", "frame": "pelvis_link", "axes": [0, 1, 2]},
        {"type": "ee_pos", "frame": "left_foot_middle", "axes": [0, 1, 2]},
        {"type": "ee_ori", "frame": "left_foot_middle", "axes": [0, 1, 2]},
        {"type": "joint", "indices": [12]},
        {"type": "ee_pos", "frame": "left_hand_palm_joint", "axes": [0, 1, 2]},
        {"type": "ee_ori", "frame": "left_hand_palm_joint", "axes": [2]},
        {"type": "ee_pos", "frame": "right_hand_palm_joint", "axes": [0, 1, 2]},
        {"type": "ee_ori", "frame": "right_hand_palm_joint", "axes": [2]},
    ]
    bezier_degree = 5

    # Load trajectory data
    q_data, v_data, T = load_yaml_solution(args.yaml_path)
    #need to loop through node to get the trajectory
    q_data = [np.array(q_data[key]) for key in q_data.keys()]
    v_data = [np.array(v_data[key]) for key in v_data.keys()]
    N = len(q_data)
    times = np.linspace(0, T, N)
    # Evaluate constraints
    print("Evaluating constraints...")
    all_vals = []
    for i in range(N):
        q = np.array(q_data[i])
        v = np.array(v_data[i])
        all_vals.append(evaluate_constraint(robot, q, v, constraint_specs))
    all_vals = np.array(all_vals).T  # shape [n_constraints, N]
    n_constraints = all_vals.shape[0]

    # Fit Bezier coefficients
    print(f"Fitting {n_constraints} Bezier curves...")
    coeffs = np.zeros((n_constraints, bezier_degree + 1))
    for i in range(n_constraints):
        coeffs[i, :] = fit_bezier_to_trajectory(all_vals[i], times, bezier_degree)

    # Save output
    save_dict = {
        'bezier_coeffs': coeffs.tolist(),
        'spline_order': bezier_degree,
        'T': [T]
    }
        # Save output with formatted style
    print(f"Saving fitted coefficients to {args.output_path}...")

    class InlineListDumper(yaml.SafeDumper):
        pass

    def represent_inline_list(dumper, data):
        return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)

    InlineListDumper.add_representer(list, represent_inline_list)

    # Convert 2D arrays to dict format for readability
    def format_for_yaml(val):
        if isinstance(val, np.ndarray):
            if val.ndim == 2:
                return {i: row.tolist() for i, row in enumerate(val)}
            else:
                return val.tolist()
        return val

    # Format main data
    main_data = {
        'T': [T],  # inline list
        'spline_order': bezier_degree,
        'bezier_coeffs': format_for_yaml(coeffs),
    }

    print(f"Saving fitted coefficients to {args.output_path}...")

    # Use inline formatting for lists
    class InlineListDumper(yaml.SafeDumper):
        pass

    def represent_inline_list(dumper, data):
        return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)

    InlineListDumper.add_representer(list, represent_inline_list)

    # Flatten bezier coeffs
    flat_coeffs = coeffs.flatten().tolist()

    export_data = {
        'T': [T],
        'bezier_coeffs': flat_coeffs
    }

    with open(args.output_path, 'w') as f:
        yaml.dump(export_data, f, Dumper=InlineListDumper, default_flow_style=False)

    print("Saved.")



    # Optional plotting
    if args.plot:
        print("Plotting results...")
        t_dense = np.linspace(0, T, 200)
        fig_cols = 4
        fig_rows = (n_constraints + fig_cols - 1) // fig_cols
        fig, axs = plt.subplots(fig_rows, fig_cols, figsize=(16, 4 * fig_rows))
        axs = axs.flatten()

        for i in range(n_constraints):
            B_dense = np.array([bezier_basis(bezier_degree, t / T) for t in t_dense])
            fitted = B_dense @ coeffs[i]
            axs[i].plot(times, all_vals[i], 'ko-', label='Evaluated')
            axs[i].plot(t_dense, fitted, 'b-', label='Fitted')
            axs[i].set_title(f'Constraint {i}')
            axs[i].legend()
            axs[i].grid(True)

        for j in range(n_constraints, len(axs)):
            axs[j].axis('off')

        plt.tight_layout()
        plt.savefig("bezier_fit_eval.png", dpi=200)
        print("Saved plot to bezier_fit_eval.png")

         # Evaluate fit quality
    print("Evaluating fit errors:")
    errors = []
    for i in range(n_constraints):
        # Evaluate Bezier on original time points
        B_eval = np.array([bezier_basis(bezier_degree, t / T) for t in times])
        fitted_vals = B_eval @ coeffs[i]
        target_vals = all_vals[i]
        mse = np.mean((fitted_vals - target_vals) ** 2)
        max_err = np.max(np.abs(fitted_vals - target_vals))
        l2_err = np.linalg.norm(fitted_vals - target_vals)
        errors.append((mse, max_err, l2_err))
        print(f"Constraint {i:2d}: MSE={mse:.3e}, Max={max_err:.3e}, L2={l2_err:.3e}")


if __name__ == '__main__':
    main()
