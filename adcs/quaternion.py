"""Quaternion helper functions.

Convention used everywhere in this project:
    q = [q0, q1, q2, q3] = [scalar, vector]   (scalar first)
    q rotates vectors from the inertial frame into the body frame, i.e.
    v_body = R(q) @ v_inertial  with R = quat_to_dcm(q).
"""
import numpy as np


def normalize(q):
    """Return q scaled to unit length."""
    return q / np.linalg.norm(q)


def multiply(p, q):
    """Hamilton product p * q."""
    p0, pv = p[0], p[1:]
    q0, qv = q[0], q[1:]
    scalar = p0 * q0 - np.dot(pv, qv)
    vector = p0 * qv + q0 * pv + np.cross(pv, qv)
    return np.concatenate(([scalar], vector))


def conjugate(q):
    """Inverse of a unit quaternion."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def skew(v):
    """Skew-symmetric matrix so that skew(a) @ b == cross(a, b)."""
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def quat_to_dcm(q):
    """Direction cosine matrix that maps inertial vectors into the body frame."""
    q0, q1, q2, q3 = q
    return np.array([
        [q0**2 + q1**2 - q2**2 - q3**2, 2 * (q1 * q2 + q0 * q3), 2 * (q1 * q3 - q0 * q2)],
        [2 * (q1 * q2 - q0 * q3), q0**2 - q1**2 + q2**2 - q3**2, 2 * (q2 * q3 + q0 * q1)],
        [2 * (q1 * q3 + q0 * q2), 2 * (q2 * q3 - q0 * q1), q0**2 - q1**2 - q2**2 + q3**2],
    ])


def omega_matrix(w):
    """4x4 matrix used in the kinematics  q_dot = 0.5 * Omega(w) @ q.

    w is the body angular rate in rad/s.
    """
    wx, wy, wz = w
    return np.array([[0.0, -wx, -wy, -wz],
                     [wx, 0.0, wz, -wy],
                     [wy, -wz, 0.0, wx],
                     [wz, wy, -wx, 0.0]])


def propagate(q, w, dt):
    """Integrate the quaternion over dt assuming w is constant over the step.

    Uses the closed-form (matrix exponential) solution, which keeps the
    quaternion at unit length much better than a plain Euler step.
    """
    w_norm = np.linalg.norm(w)
    if w_norm < 1e-12:
        return q.copy()
    half_angle = 0.5 * w_norm * dt
    Om = omega_matrix(w)
    q_new = (np.cos(half_angle) * np.eye(4) + np.sin(half_angle) / w_norm * Om) @ q
    return normalize(q_new)


def error_quaternion(q_target, q):
    """Rotation still needed to go from the current attitude q to q_target.

    Returned with a positive scalar part so it always describes the
    short way around (avoids the q / -q "unwinding" problem).
    """
    q_err = multiply(conjugate(q), q_target)
    if q_err[0] < 0:
        q_err = -q_err
    return q_err


def angle_between(q_a, q_b):
    """Smallest rotation angle (rad) between two attitudes."""
    d = abs(np.dot(q_a, q_b))
    return 2.0 * np.arccos(np.clip(d, -1.0, 1.0))


def random_quaternion(rng):
    """Uniformly random unit quaternion."""
    q = rng.normal(size=4)
    q = normalize(q)
    if q[0] < 0:
        q = -q
    return q


def from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * axis))


def dcm_to_quat(R):
    """Inverse of quat_to_dcm (Shepperd's method: pick the largest term first
    so we never divide by a number close to zero)."""
    tr = np.trace(R)
    candidates = [tr, R[0, 0], R[1, 1], R[2, 2]]
    i = int(np.argmax(candidates))
    if i == 0:
        q0 = 0.5 * np.sqrt(1 + tr)
        q = [q0, (R[1, 2] - R[2, 1]) / (4 * q0), (R[2, 0] - R[0, 2]) / (4 * q0),
             (R[0, 1] - R[1, 0]) / (4 * q0)]
    elif i == 1:
        q1 = 0.5 * np.sqrt(1 + 2 * R[0, 0] - tr)
        q = [(R[1, 2] - R[2, 1]) / (4 * q1), q1, (R[0, 1] + R[1, 0]) / (4 * q1),
             (R[0, 2] + R[2, 0]) / (4 * q1)]
    elif i == 2:
        q2 = 0.5 * np.sqrt(1 + 2 * R[1, 1] - tr)
        q = [(R[2, 0] - R[0, 2]) / (4 * q2), (R[0, 1] + R[1, 0]) / (4 * q2), q2,
             (R[1, 2] + R[2, 1]) / (4 * q2)]
    else:
        q3 = 0.5 * np.sqrt(1 + 2 * R[2, 2] - tr)
        q = [(R[0, 1] - R[1, 0]) / (4 * q3), (R[0, 2] + R[2, 0]) / (4 * q3),
             (R[1, 2] + R[2, 1]) / (4 * q3), q3]
    q = normalize(np.array(q))
    return -q if q[0] < 0 else q


def triad(b1, b2, r1, r2):
    """TRIAD attitude from two vector measurements.

    b1, b2: the vectors measured in the body frame (accel, mag)
    r1, r2: the same vectors known in the inertial frame
    Used once to give the EKF a sensible starting attitude.
    """
    def frame(v1, v2):
        t1 = v1 / np.linalg.norm(v1)
        t2 = np.cross(v1, v2)
        t2 = t2 / np.linalg.norm(t2)
        return np.column_stack((t1, t2, np.cross(t1, t2)))
    R = frame(b1, b2) @ frame(r1, r2).T
    return dcm_to_quat(R)
