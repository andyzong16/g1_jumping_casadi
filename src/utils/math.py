import casadi as ca
import numpy as np
def matrix_to_rpy_symbolic(R: ca.SX) -> ca.SX:
    """
    Symbolic conversion from rotation matrix to XYZ Euler angles.
    
    Args:
        R: CasADi SX 3x3 rotation matrix

    Returns:
        roll, pitch, yaw as CasADi SX vector (shape (3,))
    """
    roll  = ca.atan2(R[2,1], R[2,2])
    pitch = ca.asin(-R[2,0])
    yaw   = ca.atan2(R[1,0], R[0,0])
    return ca.vertcat(roll, pitch, yaw)


def matrix_to_rpy_numeric(R):
     """Convert rotation matrix to XYZ Euler angles (roll, pitch, yaw)."""
     roll = np.arctan2(R[2, 1], R[2, 2])
     pitch = np.arcsin(-R[2, 0])
     yaw = np.arctan2(R[1, 0], R[0, 0])
     return np.array([roll, pitch, yaw])

def quaternion_to_rotation_matrix(q):
    # q = [x, y, z, w]
    x, y, z, w = q[0], q[1], q[2], q[3]

    # Normalized quaternion rotation matrix
    R = ca.SX(3,3)
    R[0, 0] = 1 - 2*(y*y + z*z)
    R[0, 1] = 2*(x*y - z*w)
    R[0, 2] = 2*(x*z + y*w)
    R[1, 0] = 2*(x*y + z*w)
    R[1, 1] = 1 - 2*(x*x + z*z)
    R[1, 2] = 2*(y*z - x*w)
    R[2, 0] = 2*(x*z - y*w)
    R[2, 1] = 2*(y*z + x*w)
    R[2, 2] = 1 - 2*(x*x + y*y)

    return R

def quat_from_euler_xyz(rpy):
    """Convert Euler angles (XYZ convention) to quaternion (x, y, z, w)."""
    roll, pitch, yaw = rpy[0], rpy[1], rpy[2]
    cy = ca.cos(yaw * 0.5)
    sy = ca.sin(yaw * 0.5)
    cr = ca.cos(roll * 0.5)
    sr = ca.sin(roll * 0.5)
    cp = ca.cos(pitch * 0.5)
    sp = ca.sin(pitch * 0.5)

    qw = cy * cr * cp + sy * sr * sp
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp

    return ca.vertcat(qx, qy, qz, qw)


def euler_xyz_from_quat(quat, wrap_to_2pi: bool = False) -> tuple[float, float, float]:
    """Convert quaternion (x, y, z, w) to Euler angles (XYZ convention)."""
    q_x, q_y, q_z, q_w = quat[0], quat[1], quat[2], quat[3]

    # roll (x-axis rotation)
    sin_roll = 2.0 * (q_w * q_x + q_y * q_z)
    cos_roll = 1 - 2 * (q_x * q_x + q_y * q_y)
    roll = ca.arctan2(sin_roll, cos_roll)

    # pitch (y-axis rotation)
    sin_pitch = 2.0 * (q_w * q_y - q_z * q_x)
    pitch = ca.if_else(
        ca.fabs(sin_pitch) >= 1,
        ca.sign(sin_pitch) * (ca.pi / 2),
        ca.asin(sin_pitch)
    )

    # yaw (z-axis rotation)
    sin_yaw = 2.0 * (q_w * q_z + q_x * q_y)
    cos_yaw = 1 - 2 * (q_y * q_y + q_z * q_z)
    yaw = ca.arctan2(sin_yaw, cos_yaw)

    if wrap_to_2pi:
        roll = roll % (2 * ca.pi)
        pitch = pitch % (2 * ca.pi)
        yaw = yaw % (2 * ca.pi)

    return ca.vertcat(roll, pitch, yaw)