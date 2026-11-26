"""Quaternion Extended Kalman Filter for attitude estimation.

State (7 numbers):
    x = [q0, q1, q2, q3, bx, by, bz]
        q - attitude quaternion (inertial -> body)
        b - gyro bias [rad/s], which slowly drifts

Predict step (runs every gyro sample):
    w = gyro - b                        bias-corrected rate
    q_next = exp(0.5 * Omega(w) * dt) q   quaternion kinematics
    b_next = b                          bias modelled as a random walk

Update step (accelerometer + magnetometer):
    The accelerometer and magnetometer each measure a known inertial
    direction rotated into the body frame:
        z = [R(q) g_ref ; R(q) m_ref]
    Comparing what we measured with what our current q predicts fixes the
    attitude error that builds up from integrating a noisy, biased gyro.
    Because the gyro measures w + b, the update also lets the filter learn b.
"""
import numpy as np

from . import quaternion as quat
from .sensors import GRAVITY_REF, MAG_REF


def xi_matrix(q):
    """4x3 matrix with Omega(w) @ q == xi_matrix(q) @ w."""
    q0, q1, q2, q3 = q
    return np.array([[-q1, -q2, -q3],
                     [q0, -q3, q2],
                     [q3, q0, -q1],
                     [-q2, q1, q0]])


def measurement_model(q):
    """Predicted accelerometer and magnetometer readings for attitude q."""
    R = quat.quat_to_dcm(q)
    return np.concatenate((R @ GRAVITY_REF, R @ MAG_REF))


def numerical_jacobian(func, q, eps=1e-6):
    """Finite-difference Jacobian of func with respect to q.

    Simpler (and harder to get wrong) than deriving dR/dq by hand. I checked
    it against the analytic version in tests/test_ekf.py.
    """
    f0 = func(q)
    J = np.zeros((len(f0), len(q)))
    for i in range(len(q)):
        dq = np.zeros(len(q))
        dq[i] = eps
        J[:, i] = (func(q + dq) - func(q - dq)) / (2 * eps)
    return J


class AttitudeEKF:
    def __init__(self, gyro_noise_std=1e-3, gyro_bias_walk_std=2e-5,
                 accel_noise_std=0.02, mag_noise_std=0.03,
                 q_init=None, initial_attitude_std=0.5, initial_bias_std=0.01):
        self.x = np.zeros(7)
        self.x[:4] = [1, 0, 0, 0] if q_init is None else quat.normalize(q_init)

        self.P = np.diag([initial_attitude_std**2] * 4 + [initial_bias_std**2] * 3)
        self.sigma_gyro = gyro_noise_std
        self.sigma_bias_walk = gyro_bias_walk_std
        self.R = np.diag([accel_noise_std**2] * 3 + [mag_noise_std**2] * 3)

    @property
    def q(self):
        return self.x[:4]

    @property
    def bias(self):
        return self.x[4:]

    def predict(self, gyro, dt):
        q, b = self.x[:4], self.x[4:]
        w = gyro - b

        # State propagation
        q_next = quat.propagate(q, w, dt)

        # Jacobian F = d(x_next)/d(x)
        F = np.eye(7)
        w_norm = np.linalg.norm(w)
        if w_norm > 1e-12:
            half = 0.5 * w_norm * dt
            F[:4, :4] = np.cos(half) * np.eye(4) + np.sin(half) / w_norm * quat.omega_matrix(w)
        F[:4, 4:] = -0.5 * dt * xi_matrix(q)      # bias shows up with a minus sign in w

        # Process noise: gyro white noise enters through the quaternion,
        # bias random walk enters the bias states.
        Xi = xi_matrix(q)
        Qd = np.zeros((7, 7))
        Qd[:4, :4] = (0.5 * dt) ** 2 * self.sigma_gyro**2 * Xi @ Xi.T
        Qd[4:, 4:] = self.sigma_bias_walk**2 * dt * np.eye(3)

        self.x[:4] = q_next
        self.P = F @ self.P @ F.T + Qd

    def update(self, accel, mag):
        z = np.concatenate((accel, mag))
        q = self.x[:4]

        z_pred = measurement_model(q)
        H = np.zeros((6, 7))
        H[:, :4] = numerical_jacobian(measurement_model, q)   # bias does not affect z

        y = z - z_pred                         # innovation
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)    # Kalman gain

        self.x = self.x + K @ y
        self.x[:4] = quat.normalize(self.x[:4])
        # Joseph form keeps P symmetric and positive definite
        I_KH = np.eye(7) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

        # q and -q are the same attitude. Keep q0 >= 0 so plots don't jump,
        # and flip the matching covariance terms too.
        if self.x[0] < 0:
            self.x[:4] = -self.x[:4]
            M = np.diag([-1.0] * 4 + [1.0] * 3)
            self.P = M @ self.P @ M
