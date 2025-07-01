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