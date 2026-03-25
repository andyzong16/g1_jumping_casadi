import numpy as np
import pinocchio as pin
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.utils.math import matrix_to_rpy_numeric
from fit_virtual_constraints import fit_bezier_curve, evaluate_bezier, save_yaml

# Can give 3m/s vel but traj doesn't look great: python human_data/ingest_data.py --csv /home/zolkin/AmberLab/datasets/LAFAN1_Retargeting_Dataset/g1/run1_subject2.csv --urdf rsc/g1/g1_21j.urdf --mesh-dir rsc/g1 --start 5689 --stop 5721 --threshold 0.02
# Very periodic, 2.6 m/s ish: python human_data/ingest_data.py --csv /home/zolkin/AmberLab/datasets/LAFAN1_Retargeting_Dataset/g1/run2_subject1.csv --urdf rsc/g1/g1_21j.urdf --mesh-dir rsc/g1 --start 1154 --stop 1199 --threshold 0.02
# Fast (3.2 ish): python human_data/ingest_data.py --csv /home/zolkin/AmberLab/datasets/LAFAN1_Retargeting_Dataset/g1/run2_subject1.csv --urdf rsc/g1/g1_21j.urdf --mesh-dir rsc/g1 --start 5935 --stop 5944 --threshold 0.03
# Fast (3.2 ish): python human_data/ingest_data.py --csv /home/zolkin/AmberLab/datasets/LAFAN1_Retargeting_Dataset/g1/run2_subject1.csv --urdf rsc/g1/g1_21j.urdf --mesh-dir rsc/g1 --start 5931 --stop 5941 --threshold 0.03


# CSV column order for 29 joints (after the 7-element floating base)
CSV_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

BASE_POS_NAMES = ["base_x", "base_y", "base_z"]
BASE_ORI_NAMES = ["base_roll", "base_pitch", "base_yaw"]
BASE_QUAT_NAMES = ["base_qx", "base_qy", "base_qz", "base_qw"]
BASE_NAMES = BASE_POS_NAMES + BASE_ORI_NAMES
BASE_VEL_NAMES = ["base_vx", "base_vy", "base_vz",
                   "base_wx", "base_wy", "base_wz"]


def parse_csv(file_path):
    """Load a CSV file into a numpy array and validate the column count.

    Args:
        file_path: Path to the CSV file.

    Returns:
        np.ndarray of shape (N, 36) — one row per frame.
    """
    data = np.loadtxt(file_path, delimiter=',')
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] != 36:
        raise ValueError(
            f"Expected 36 columns in CSV, got {data.shape[1]}"
        )
    return data


def build_csv_to_q_mapping(robot):
    """Build a list of (csv_column, q_index) pairs that maps CSV joint
    columns to the robot's configuration vector.

    Args:
        robot: Robot instance with a Pinocchio model.

    Returns:
        List of (csv_col, q_idx) tuples for the actuated joints that
        exist in both the CSV and the robot model.
    """
    mapping = []
    for csv_joint_idx, name in enumerate(CSV_JOINT_NAMES):
        joint_id = robot.model.getJointId(name)
        if joint_id < robot.model.njoints:
            q_idx = robot.model.joints[joint_id].idx_q
            csv_col = 7 + csv_joint_idx  # first 7 cols are floating base
            mapping.append((csv_col, q_idx))
    return mapping


def build_q_trajectory(raw_data, robot):
    """Convert raw CSV data into a trajectory of Pinocchio configuration
    vectors.

    Args:
        raw_data: np.ndarray of shape (N, 36) from ``parse_csv``.
        robot: Robot instance with a Pinocchio model.

    Returns:
        np.ndarray of shape (N, nq).
    """
    mapping = build_csv_to_q_mapping(robot)
    n_frames = raw_data.shape[0]
    q_traj = np.zeros((n_frames, robot.model.nq))

    q_neutral = pin.neutral(robot.model)

    for k in range(n_frames):
        q = q_neutral.copy()
        # Floating base: positions (x, y, z) and quaternion (qx, qy, qz, qw)
        q[0:7] = raw_data[k, 0:7]
        # Normalize quaternion
        quat_norm = np.linalg.norm(q[3:7])
        if quat_norm > 1e-10:
            q[3:7] /= quat_norm
        # Matched actuated joints
        for csv_col, q_idx in mapping:
            q[q_idx] = raw_data[k, csv_col]
        q_traj[k] = q

    return q_traj


def quat_to_rpy_numeric(quat):
    """Convert a quaternion [x, y, z, w] to roll-pitch-yaw using the
    same convention as ``matrix_to_rpy_numeric``.

    Args:
        quat: Array-like of length 4 — (x, y, z, w).

    Returns:
        np.ndarray of shape (3,) — (roll, pitch, yaw).
    """
    x, y, z, w = quat[0], quat[1], quat[2], quat[3]
    R = np.array([
        [1 - 2*(y*y + z*z),  2*(x*y - z*w),      2*(x*z + y*w)],
        [2*(x*y + z*w),      1 - 2*(x*x + z*z),  2*(y*z - x*w)],
        [2*(x*z - y*w),      2*(y*z + x*w),       1 - 2*(x*x + y*y)],
    ])
    return matrix_to_rpy_numeric(R)


def q_to_rpy_config(q, nj_act):
    """Convert a Pinocchio q (with quaternion base) to an RPY-based
    configuration vector of dimension nv.

    Args:
        q: Configuration vector of length nq (xyz + quat + joints).
        nj_act: Number of actuated joints.

    Returns:
        np.ndarray of length (6 + nj_act).
    """
    rpy = quat_to_rpy_numeric(q[3:7])
    return np.concatenate([q[0:3], rpy, q[7:]])


def extract_base_rpy_trajectory(q_segment):
    """Convert quaternion orientations in a q trajectory to RPY.

    Args:
        q_segment: np.ndarray of shape (N, nq) with quaternion at
            columns 3:7.

    Returns:
        np.ndarray of shape (N, 3) — (roll, pitch, yaw) per frame.
    """
    n = q_segment.shape[0]
    rpy = np.zeros((n, 3))
    for k in range(n):
        rpy[k] = quat_to_rpy_numeric(q_segment[k, 3:7])
    return rpy


def find_most_periodic_segment(q_traj, robot, start_idx, stop_idx,
                               min_length=1, candidate_starts=None):
    """Find the sub-segment of q_traj[start_idx:stop_idx] whose start
    and end are most periodic under the relabel (mirror) symmetry.

    Args:
        q_traj: np.ndarray of shape (N, nq).
        robot: Robot instance (must provide ``get_relabel_matrix()``).
        start_idx: First index of the search window.
        stop_idx: Last index of the search window (inclusive).
        min_length: Minimum segment length (in frames).
        candidate_starts: Optional list of indices to consider as segment
            starts. When provided, only these indices are used in the
            outer loop instead of all indices in the search window.

    Returns:
        (best_i, best_j, best_error) tuple.
    """
    R = robot.get_relabel_matrix()

    # Precompute RPY configs for the search window
    q_rpy_all = {}
    for k in range(start_idx, stop_idx + 1):
        q_rpy_all[k] = q_to_rpy_config(q_traj[k], robot.nj_act)

    best_i, best_j = start_idx, start_idx + min_length
    best_error = np.inf

    if candidate_starts is not None:
        starts = [s for s in candidate_starts if start_idx <= s <= stop_idx]
    else:
        starts = range(start_idx, stop_idx + 1)

    for i in starts:
        for j in range(i + min_length, stop_idx + 1):
            relabeled = R @ q_rpy_all[i]
            error_vec = relabeled - q_rpy_all[j]
            # Ignore forward translation (X)
            error_vec[0] = 0.0
            error = np.linalg.norm(error_vec)
            if error < best_error:
                best_error = error
                best_i = i
                best_j = j


    print(f"Best periodic segment: [{best_i}, {best_j}] "
          f"(length {best_j - best_i}), error = {best_error:.6f}")
    return best_i, best_j, best_error


def compute_foot_positions(q_traj, robot, frame_name):
    """Compute the world-frame position of a foot frame at every
    configuration in q_traj.

    Args:
        q_traj: np.ndarray of shape (N, nq).
        robot: Robot instance.
        frame_name: Name of the foot frame.

    Returns:
        np.ndarray of shape (N, 3).
    """
    frame_id = robot.get_frame_id(frame_name)
    n = q_traj.shape[0]
    positions = np.zeros((n, 3))

    for k in range(n):
        q = q_traj[k]
        pin.forwardKinematics(robot.model, robot.data, q)
        pin.framesForwardKinematics(robot.model, robot.data, q)
        positions[k] = robot.data.oMf[frame_id].translation.copy()

    return positions


def detect_contact_phases(foot_z, ground_threshold):
    """Detect contact phases from foot Z-height data.

    Args:
        foot_z: 1-D array of foot Z positions.
        ground_threshold: Height below which the foot is considered in
            contact with the ground.

    Returns:
        (in_contact, intervals) where ``in_contact`` is a bool array
        and ``intervals`` is a list of (start, end) index pairs for
        contiguous contact phases.
    """
    in_contact = foot_z < ground_threshold
    intervals = []
    diff = np.diff(in_contact.astype(int))
    starts = np.where(diff == 1)[0] + 1
    ends = np.where(diff == -1)[0] + 1

    # Handle edge cases where contact begins at the start or ends at
    # the end of the array.
    if in_contact[0]:
        starts = np.concatenate([[0], starts])
    if in_contact[-1]:
        ends = np.concatenate([ends, [len(in_contact)]])

    for s, e in zip(starts, ends):
        intervals.append((s, e))

    return in_contact, intervals


def classify_frames_into_domains(foot_contacts, min_domain_frames=2):
    """Classify each frame into a contact domain based on per-foot contact
    boolean arrays.

    Groups consecutive frames sharing the same contact state into domain
    segments. Segments shorter than ``min_domain_frames`` are merged into
    the preceding (or following) segment.

    Args:
        foot_contacts: Dict mapping foot frame name to a bool array of
            length N (True when that foot is in contact).
        min_domain_frames: Minimum number of frames a domain must span.

    Returns:
        List of dicts with keys ``domain_type``, ``domain_name``,
        ``start_idx``, ``end_idx`` (exclusive), and ``contact_frames``.
    """
    frame_names = list(foot_contacts.keys())
    arrays = list(foot_contacts.values())
    n = len(arrays[0])
    n_feet = len(frame_names)

    def _contact_state(k):
        """Return (domain_type, contact_frames) for frame k."""
        contacts = [name for name, arr in zip(frame_names, arrays)
                    if bool(arr[k])]
        if len(contacts) == 0:
            return "flight_phase", []
        elif len(contacts) == n_feet and n_feet > 1:
            return "double_support", contacts
        else:
            return "single_support", contacts

    # Build raw segments of consecutive identical contact states
    segments = []
    cur_type, cur_contacts = _contact_state(0)
    cur_start = 0
    for k in range(1, n):
        frame_type, frame_contacts = _contact_state(k)
        if frame_type != cur_type or frame_contacts != cur_contacts:
            segments.append({
                "domain_type": cur_type,
                "start_idx": cur_start,
                "end_idx": k,
                "contact_frames": cur_contacts,
            })
            cur_type = frame_type
            cur_contacts = frame_contacts
            cur_start = k - 1
    segments.append({
        "domain_type": cur_type,
        "start_idx": cur_start,
        "end_idx": n,
        "contact_frames": cur_contacts,
    })

    # Merge segments that are too short
    merged = [segments[0]]
    for seg in segments[1:]:
        length = seg["end_idx"] - seg["start_idx"]
        if length < min_domain_frames:
            merged[-1]["end_idx"] = seg["end_idx"]
        else:
            merged.append(seg)
    # Check if the first segment is too short after initial pass
    if len(merged) > 1:
        first_len = merged[0]["end_idx"] - merged[0]["start_idx"]
        if first_len < min_domain_frames:
            merged[1]["start_idx"] = merged[0]["start_idx"]
            merged.pop(0)
    segments = merged

    # Assign unique domain names (append suffix for duplicates)
    type_counts = {}
    for seg in segments:
        dt = seg["domain_type"]
        type_counts[dt] = type_counts.get(dt, 0) + 1
        if type_counts[dt] == 1:
            seg["domain_name"] = dt
        else:
            seg["domain_name"] = f"{dt}_{type_counts[dt]}"

    return segments


def compute_velocities(q_traj, robot, fps):
    """Estimate generalized velocities from sequential configurations
    using ``pin.difference``.

    Args:
        q_traj: np.ndarray of shape (N, nq).
        robot: Robot instance.
        fps: Frames per second of the recording.

    Returns:
        np.ndarray of shape (N, nv).
    """
    n = q_traj.shape[0]
    nv = robot.model.nv
    v = np.zeros((n, nv))

    for k in range(n - 1):
        v[k] = pin.difference(robot.model, q_traj[k], q_traj[k + 1]) * fps

    # Last frame copies from second-to-last
    v[-1] = v[-2]
    return v


def get_joint_names(robot):
    """Return the list of actuated joint names in model order.

    Args:
        robot: Robot instance.

    Returns:
        List of joint name strings.
    """
    names = []
    for i in range(2, 2 + robot.nj_act):
        names.append(robot.model.names[i])
    return names


def _plot_domain_beziers(ax, channel_name, domain_segments, bezier_coeffs_dict,
                         n_frames):
    """Overlay per-domain Bezier fits on an axis.

    Args:
        ax: Matplotlib axis.
        channel_name: Name of the channel (joint or base) to look up.
        domain_segments: List of domain segment dicts.
        bezier_coeffs_dict: Dict mapping domain_name -> {channel: coeffs}.
        n_frames: Total number of frames in the segment.
    """
    domain_colors = {
        "single_support": "red",
        "flight_phase": "orange",
        "double_support": "green",
    }
    for seg in domain_segments:
        dname = seg["domain_name"]
        coeffs = bezier_coeffs_dict.get(dname, {})
        if channel_name not in coeffs:
            continue
        s, e = seg["start_idx"], seg["end_idx"]
        n_dom = e - s
        t_global = np.linspace(s / max(n_frames - 1, 1),
                               (e - 1) / max(n_frames - 1, 1), 50)
        t_local = np.linspace(0, 1, 50)
        fitted = evaluate_bezier(coeffs[channel_name], t_local)
        color = domain_colors.get(seg["domain_type"], "gray")
        ax.plot(t_global, fitted, '--', color=color, linewidth=0.8)


def _add_domain_boundaries(ax, domain_segments, n_frames):
    """Draw vertical dashed lines at domain boundaries.

    Args:
        ax: Matplotlib axis.
        domain_segments: List of domain segment dicts.
        n_frames: Total number of frames.
    """
    for seg in domain_segments:
        if seg["start_idx"] > 0:
            x = seg["start_idx"] / max(n_frames - 1, 1)
            ax.axvline(x=x, color='gray', linestyle=':', alpha=0.5,
                       linewidth=0.7)


def plot_results(joint_names, q_segment, v_segment, bezier_pos_coeffs,
                 bezier_vel_coeffs, foot_positions, foot_contacts,
                 ground_threshold, output_dir,
                 base_pos_rpy, base_vel, domain_segments=None):
    """Generate and save summary figures.

    Args:
        joint_names: List of actuated joint names.
        q_segment: np.ndarray (N, nq) -- position segment.
        v_segment: np.ndarray (N, nv) -- velocity segment.
        bezier_pos_coeffs: Dict mapping domain_name -> {channel: coeffs}.
        bezier_vel_coeffs: Dict mapping domain_name -> {channel: coeffs}.
        foot_positions: Dict mapping foot frame name to np.ndarray (N, 3).
        foot_contacts: Dict mapping foot frame name to bool array.
        ground_threshold: Threshold used for contact detection.
        output_dir: Directory to save figures.
        base_pos_rpy: np.ndarray (N, 6) -- [x, y, z, roll, pitch, yaw].
        base_vel: np.ndarray (N, 6) -- [vx, vy, vz, wx, wy, wz].
        domain_segments: Optional list of domain segment dicts for
            per-domain Bezier overlays.
    """
    os.makedirs(output_dir, exist_ok=True)
    n_joints = len(joint_names)
    n_frames = q_segment.shape[0]
    t_norm = np.linspace(0, 1, n_frames)

    ncols = 4
    nrows = int(np.ceil(n_joints / ncols))

    # --- Figure 1: Joint positions + Bezier fit ---
    fig1, axes1 = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes1 = axes1.flatten()
    for idx, jname in enumerate(joint_names):
        ax = axes1[idx]
        q_col = 7 + idx
        ax.plot(t_norm, q_segment[:, q_col], 'b-', linewidth=0.8,
                label='data')
        if domain_segments is not None:
            _plot_domain_beziers(ax, jname, domain_segments,
                                 bezier_pos_coeffs, n_frames)
            _add_domain_boundaries(ax, domain_segments, n_frames)
        ax.set_title(jname, fontsize=7)
        ax.grid(True)
        ax.tick_params(labelsize=6)
    for idx in range(n_joints, len(axes1)):
        axes1[idx].set_visible(False)
    fig1.suptitle('Joint Positions', fontsize=10)
    fig1.tight_layout()
    fig1.savefig(os.path.join(output_dir, 'joint_positions.png'), dpi=150)
    plt.close(fig1)

    # --- Figure 2: Joint velocities + Bezier fit ---
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes2 = axes2.flatten()
    for idx, jname in enumerate(joint_names):
        ax = axes2[idx]
        v_col = 6 + idx
        ax.plot(t_norm, v_segment[:, v_col], 'b-', linewidth=0.8,
                label='data')
        if domain_segments is not None:
            _plot_domain_beziers(ax, jname, domain_segments,
                                 bezier_vel_coeffs, n_frames)
            _add_domain_boundaries(ax, domain_segments, n_frames)
        ax.set_title(jname, fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(True)
    for idx in range(n_joints, len(axes2)):
        axes2[idx].set_visible(False)
    fig2.suptitle('Joint Velocities', fontsize=10)
    fig2.tight_layout()
    fig2.savefig(os.path.join(output_dir, 'joint_velocities.png'), dpi=150)
    plt.close(fig2)

    # --- Figure 3: Foot Z positions + contact shading ---
    foot_frame_names = list(foot_positions.keys())
    n_foot = len(foot_frame_names)
    fig3, axes3 = plt.subplots(n_foot, 1, figsize=(10, 3 * n_foot),
                               sharex=True, squeeze=False)
    frames = np.arange(n_frames)
    colors = ['b', 'r', 'g', 'm', 'c']

    for i, frame_name in enumerate(foot_frame_names):
        ax = axes3[i, 0]
        color = colors[i % len(colors)]
        ax.plot(frames, foot_positions[frame_name][:, 2], color=color,
                linestyle='-', label=f'{frame_name} Z')
        ax.axhline(ground_threshold, color='gray', linestyle='--',
                   label='threshold')
        for (s, e) in _contact_intervals(foot_contacts[frame_name]):
            ax.axvspan(s, e, alpha=0.2, color='green')
        ax.set_ylabel('Z (m)')
        ax.set_title(f'{frame_name} Contact')
        ax.legend(fontsize=7)

    axes3[-1, 0].set_xlabel('Frame')
    fig3.tight_layout()
    fig3.savefig(os.path.join(output_dir, 'foot_contacts.png'), dpi=150)
    plt.close(fig3)

    # --- Figure 4: Base positions + orientation with Bezier fit ---
    fig4, axes4 = plt.subplots(2, 3, figsize=(12, 6))
    axes4 = axes4.flatten()
    for idx, bname in enumerate(BASE_NAMES):
        ax = axes4[idx]
        ax.plot(t_norm, base_pos_rpy[:, idx], 'b-', linewidth=0.8,
                label='data')
        if domain_segments is not None:
            _plot_domain_beziers(ax, bname, domain_segments,
                                 bezier_pos_coeffs, n_frames)
            _add_domain_boundaries(ax, domain_segments, n_frames)
        ax.set_title(bname, fontsize=8)
        ax.tick_params(labelsize=6)
        ax.grid(True)
    fig4.suptitle('Base Position & Orientation', fontsize=10)
    fig4.tight_layout()
    fig4.savefig(os.path.join(output_dir, 'base_positions.png'), dpi=150)
    plt.close(fig4)

    # --- Figure 5: Base velocities with Bezier fit ---
    fig5, axes5 = plt.subplots(2, 3, figsize=(12, 6))
    axes5 = axes5.flatten()
    for idx, bname in enumerate(BASE_VEL_NAMES):
        ax = axes5[idx]
        ax.plot(t_norm, base_vel[:, idx], 'b-', linewidth=0.8,
                label='data')
        if domain_segments is not None:
            _plot_domain_beziers(ax, bname, domain_segments,
                                 bezier_vel_coeffs, n_frames)
            _add_domain_boundaries(ax, domain_segments, n_frames)
        ax.set_title(bname, fontsize=8)
        ax.tick_params(labelsize=6)
        ax.grid(True)
    fig5.suptitle('Base Velocities', fontsize=10)
    fig5.tight_layout()
    fig5.savefig(os.path.join(output_dir, 'base_velocities.png'), dpi=150)
    plt.close(fig5)

    print(f"Plots saved to {output_dir}")


def _contact_intervals(contact_bool):
    """Helper to extract (start, end) intervals from a boolean contact
    array for plotting."""
    intervals = []
    diff = np.diff(contact_bool.astype(int))
    starts = np.where(diff == 1)[0] + 1
    ends = np.where(diff == -1)[0] + 1
    if contact_bool[0]:
        starts = np.concatenate([[0], starts])
    if contact_bool[-1]:
        ends = np.concatenate([ends, [len(contact_bool)]])
    for s, e in zip(starts, ends):
        intervals.append((s, e))
    return intervals


def fit_bezier_for_domain(q_domain, v_domain, joint_names, bezier_degree):
    """Fit Bezier curves for one domain's worth of trajectory data.

    Fits position and velocity Bezier polynomials for each actuated joint
    and the 6 base channels (xyz + rpy).

    Args:
        q_domain: np.ndarray (M, nq) -- position data for this domain.
        v_domain: np.ndarray (M, nv) -- velocity data for this domain.
        joint_names: List of actuated joint names.
        bezier_degree: Requested degree of the Bezier polynomial fit.

    Returns:
        Tuple of (bezier_pos_coeffs, bezier_vel_coeffs, effective_degree), each a dict
        mapping channel name -> np.ndarray of coefficients.
    """
    n_frames = q_domain.shape[0]
    effective_degree = min(bezier_degree, max(n_frames - 1, 1))

    bezier_pos_coeffs = {}
    bezier_vel_coeffs = {}

    # Actuated joints
    for idx, jname in enumerate(joint_names):
        q_col = 7 + idx
        v_col = 6 + idx
        bezier_pos_coeffs[jname] = fit_bezier_curve(
            q_domain[:, q_col], degree=effective_degree)
        bezier_vel_coeffs[jname] = fit_bezier_curve(
            v_domain[:, v_col], degree=effective_degree)

    # Base position and orientation (RPY)
    base_rpy = extract_base_rpy_trajectory(q_domain)
    base_pos_rpy = np.hstack([q_domain[:, 0:3], base_rpy])
    base_vel = v_domain[:, 0:6]

    for idx, bname in enumerate(BASE_NAMES):
        bezier_pos_coeffs[bname] = fit_bezier_curve(
            base_pos_rpy[:, idx], degree=effective_degree)

    # Base quaternion (qx, qy, qz, qw at q[3:7])
    for idx, qname in enumerate(BASE_QUAT_NAMES):
        bezier_pos_coeffs[qname] = fit_bezier_curve(
            q_domain[:, 3 + idx], degree=effective_degree)

    # Base velocities
    for idx, bname in enumerate(BASE_VEL_NAMES):
        bezier_vel_coeffs[bname] = fit_bezier_curve(
            base_vel[:, idx], degree=effective_degree)

    return bezier_pos_coeffs, bezier_vel_coeffs, effective_degree


def build_solution_yaml(domain_segments, q_segment, v_segment, joint_names,
                        all_bezier_pos_coeffs, all_bezier_vel_coeffs,
                        fps, bezier_degree):
    """Build a multi-domain solution dict matching the codebase YAML
    convention.

    Args:
        domain_segments: List of segment dicts from
            ``classify_frames_into_domains()``.
        q_segment: np.ndarray (N, nq) -- full segment positions.
        v_segment: np.ndarray (N, nv) -- full segment velocities.
        joint_names: List of actuated joint names.
        all_bezier_pos_coeffs: Dict mapping domain_name ->
            {channel: coeffs}.
        all_bezier_vel_coeffs: Dict mapping domain_name ->
            {channel: coeffs}.
        fps: Frames per second.
        bezier_degree: Dict of degrees of the fitted Bezier polynomials.

    Returns:
        Dict ready to be saved as YAML.
    """
    domain_sequence = [seg["domain_name"] for seg in domain_segments]
    solution = {"domain_sequence": domain_sequence}

    for seg in domain_segments:
        s, e = seg["start_idx"], seg["end_idx"]
        dname = seg["domain_name"]
        deg = bezier_degree[seg["domain_name"]]
        q_dom = q_segment[s:e]
        v_dom = v_segment[s:e]
        n_dom = q_dom.shape[0]
        duration = max(n_dom - 1, 1) / fps

        q_dict = {}
        for k in range(n_dom):
            q_dict[k] = q_dom[k].tolist()

        v_dict = {}
        for k in range(n_dom):
            v_dict[k] = v_dom[k].tolist()

        pos_coeffs = all_bezier_pos_coeffs[dname]
        vel_coeffs = all_bezier_vel_coeffs[dname]

        bezier_joints = {}
        bezier_joint_vels = {}
        for jname in joint_names:
            if jname in pos_coeffs:
                bezier_joints[jname] = pos_coeffs[jname].tolist()
            if jname in vel_coeffs:
                bezier_joint_vels[jname] = vel_coeffs[jname].tolist()

        # Base frame bezier coefficients (position, orientation, quaternion)
        pos_key_map = {
            "base_x": "pos_x", "base_y": "pos_y", "base_z": "pos_z",
            "base_roll": "ori_x", "base_pitch": "ori_y", "base_yaw": "ori_z",
            "base_qx": "quat_x", "base_qy": "quat_y",
            "base_qz": "quat_z", "base_qw": "quat_w",
        }
        pelvis_frame = {}
        for old_name, new_name in pos_key_map.items():
            if old_name in pos_coeffs:
                pelvis_frame[new_name] = pos_coeffs[old_name].tolist()

        # Base frame velocity bezier coefficients (linear + angular)
        vel_key_map = {
            "base_vx": "pos_x", "base_vy": "pos_y", "base_vz": "pos_z",
            "base_wx": "ori_x", "base_wy": "ori_y", "base_wz": "ori_z",
        }
        pelvis_frame_vel = {}
        for old_name, new_name in vel_key_map.items():
            if old_name in vel_coeffs:
                pelvis_frame_vel[new_name] = vel_coeffs[old_name].tolist()

        solution[dname] = {
            "T": [duration],
            "contact_frames": seg["contact_frames"],
            "joint_order": joint_names,
            "q": q_dict,
            "v": v_dict,
            "bezier_coeffs": {
                "joints": bezier_joints,
                "frames": {"pelvis_link": pelvis_frame},
                "joint_vels": bezier_joint_vels,
                "frame_vels": {"pelvis_link": pelvis_frame_vel},
            },
            "spline_order": deg,
        }

    return solution


def ingest_data(file_path, robot, start_idx, stop_idx, ground_threshold,
                foot_frames=["left_toe", "right_toe"],
                bezier_degree=5, output_path=None):
    """Ingest human motion-capture data from a CSV, find the most periodic
    segment, fit Bezier splines, and write a solution YAML.

    Args:
        file_path: Path to the CSV file (30 FPS, 36 columns).
        robot: Robot instance (e.g. G1Robot).
        start_idx: Start of search window for periodicity.
        stop_idx: End of search window for periodicity.
        ground_threshold: Foot Z threshold for contact detection.
        foot_frames: List of foot frame names to check for ground
            contact. Only these frames will have FK computed and
            contact detected.
        bezier_degree: Degree of the Bezier polynomial fit.
        output_path: Path for the output YAML. Defaults to a file
            next to the CSV.
    """
    fps = 30.0

    # 1. Parse CSV
    print(f"Loading CSV from {file_path}")
    raw_data = parse_csv(file_path)
    print(f"  Loaded {raw_data.shape[0]} frames, {raw_data.shape[1]} columns")

    # 2. Build full q trajectory
    q_traj = build_q_trajectory(raw_data, robot)
    print(f"  Built q trajectory: shape {q_traj.shape}")

    # 3. Compute foot contact onsets over the search window to restrict
    #    the periodic search to start at foot-strike events.
    search_slice = q_traj[start_idx:stop_idx + 1]
    candidate_starts = set()
    candidate_foot_pos = np.zeros(3)

    for frame_name in foot_frames:
        search_pos = compute_foot_positions(search_slice, robot, frame_name)
        contact_search, _ = detect_contact_phases(
            search_pos[:, 2], ground_threshold)
        candidate_foot_pos = search_pos[contact_search, :]
        if contact_search[0]:
            candidate_starts.add(start_idx)
        diff = np.diff(contact_search.astype(int))
        onsets = np.where(diff == 1)[0] + 1
        candidate_starts.update((onsets + start_idx).tolist())

    candidate_starts = sorted(candidate_starts)

    print(f"  Contact onset candidate starts ({len(candidate_starts)}): "
          f"{candidate_starts}")

    # 4. Find the most periodic segment (restricted to contact onsets)
    best_i, best_j, error = find_most_periodic_segment(
        q_traj, robot, start_idx, stop_idx,
        candidate_starts=candidate_starts
    )

    # 5. Extract segment
    q_segment = q_traj[best_i:best_j + 1]

    # Set to start at (x,y) = (0,0)
    q_segment[:, :3] -= candidate_foot_pos[0, :3]

    n_segment = q_segment.shape[0]
    duration = (n_segment - 1) / fps

    # 6. Compute velocities
    v_segment = compute_velocities(q_segment, robot, fps)

    # 7-8. FK foot positions and detect contact phases
    foot_positions = {}
    foot_contacts = {}
    foot_intervals = {}

    for frame_name in foot_frames:
        pos = compute_foot_positions(q_segment, robot, frame_name)
        contact, intervals = detect_contact_phases(pos[:, 2], ground_threshold)
        foot_positions[frame_name] = pos
        foot_contacts[frame_name] = contact
        foot_intervals[frame_name] = intervals
        print(f"  {frame_name} contact intervals: {intervals}")

    # 8b. Classify frames into domains
    domain_segments = classify_frames_into_domains(foot_contacts)
    print(f"  Detected {len(domain_segments)} domains:")
    for seg in domain_segments:
        n_dom = seg["end_idx"] - seg["start_idx"]
        print(f"    {seg['domain_name']}: frames [{seg['start_idx']}, "
              f"{seg['end_idx']}), {n_dom} frames, "
              f"contacts={seg['contact_frames']}")

    # 9. Fit Bezier curves per domain
    joint_names = get_joint_names(robot)
    all_bezier_pos_coeffs = {}
    all_bezier_vel_coeffs = {}
    degree = {}

    for seg in domain_segments:
        s, e = seg["start_idx"], seg["end_idx"]
        q_dom = q_segment[s:e]
        v_dom = v_segment[s:e]

        pos_coeffs, vel_coeffs, effective_degree = fit_bezier_for_domain(
            q_dom, v_dom, joint_names, bezier_degree
        )
        all_bezier_pos_coeffs[seg["domain_name"]] = pos_coeffs
        all_bezier_vel_coeffs[seg["domain_name"]] = vel_coeffs
        degree[seg["domain_name"]] = effective_degree

    print(f"  Fitted Bezier curves for {len(domain_segments)} domains "
          f"({len(joint_names)} joints + 6 base per domain, "
          f"degree {degree})")

    # 10. Determine output paths
    if output_path is None:
        csv_stem = os.path.splitext(os.path.basename(file_path))[0]
        output_dir = os.path.join("results", "human_data", csv_stem)
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, csv_stem + "_solution.yaml")
    else:
        output_dir = os.path.dirname(os.path.abspath(output_path))
    plot_dir = os.path.join(output_dir, 'plots')

    base_rpy = extract_base_rpy_trajectory(q_segment)
    base_pos_rpy = np.hstack([q_segment[:, 0:3], base_rpy])
    base_vel = v_segment[:, 0:6]

    plot_results(
        joint_names, q_segment, v_segment,
        all_bezier_pos_coeffs, all_bezier_vel_coeffs,
        foot_positions, foot_contacts,
        ground_threshold, plot_dir,
        base_pos_rpy, base_vel,
        domain_segments=domain_segments,
    )

    # 11. Build and save multi-domain YAML
    solution = build_solution_yaml(
        domain_segments, q_segment, v_segment, joint_names,
        all_bezier_pos_coeffs, all_bezier_vel_coeffs,
        fps, degree,
    )

    save_yaml(solution, output_path)
    print(f"  Solution saved to {output_path}")

    return solution


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest human motion-capture CSV data and produce a "
                    "trajectory solution YAML with Bezier fits."
    )
    parser.add_argument("--csv", required=True,
                        help="Path to the CSV file (30 FPS, 36 columns)")
    parser.add_argument("--urdf", required=True,
                        help="Path to the robot URDF file")
    parser.add_argument("--mesh-dir", required=True,
                        help="Path to the mesh directory for the URDF")
    parser.add_argument("--start", type=int, required=True,
                        help="Start index for the periodicity search window")
    parser.add_argument("--stop", type=int, required=True,
                        help="Stop index for the periodicity search window")
    parser.add_argument("--threshold", type=float, default=0.02,
                        help="Ground contact threshold in metres "
                             "(default: 0.02)")
    parser.add_argument("--output", default=None,
                        help="Output YAML path (default: <csv>_solution.yaml)")
    parser.add_argument("--bezier-degree", type=int, default=5,
                        help="Bezier polynomial degree (default: 5)")
    parser.add_argument("--foot-frames", nargs="+",
                        default=["left_foot_middle", "right_foot_middle"],
                        help="Foot frame names to check for ground contact "
                             "(default: left_foot_middle right_foot_middle)")

    args = parser.parse_args()

    from src.g1_robot import G1Robot
    robot = G1Robot(urdf_path=args.urdf, mesh_dir=args.mesh_dir)

    ingest_data(
        file_path=args.csv,
        robot=robot,
        start_idx=args.start,
        stop_idx=args.stop,
        ground_threshold=args.threshold,
        foot_frames=args.foot_frames,
        bezier_degree=args.bezier_degree,
        output_path=args.output,
    )
