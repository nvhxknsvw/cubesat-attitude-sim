"""Simulated attitude sensors: gyro, accelerometer, magnetometer.

Reference vectors (inertial frame):
    GRAVITY_REF - "down" direction. On the ground test bench (air bearing or
                  Helmholtz-cage setup) the accelerometer sees gravity, so it
                  gives a second reference direction. In orbit an
                  accelerometer reads almost zero (free fall) and a sun
                  sensor would take its place; see the README.
    MAG_REF     - Earth's magnetic field direction. Has a big vertical
                  component, like at mid latitudes.
Both are unit vectors because the EKF only uses their directions.
"""
import numpy as np

from . import quaternion as quat

GRAVITY_REF = np.array([0.0, 0.0, 1.0])
MAG_REF = np.array([0.5, 0.0, 0.866])
MAG_REF = MAG_REF / np.linalg.norm(MAG_REF)


class SensorModel:
    """Noise numbers are in the range of a cheap MEMS IMU + magnetometer."""

    def __init__(self, rng,
                 gyro_noise_std=1e-3,        # rad/s white noise (~0.06 deg/s)
                 gyro_bias_init_std=5e-3,    # rad/s starting bias (~0.3 deg/s)
                 gyro_bias_walk_std=2e-5,    # rad/s per sqrt(s), bias drift
                 accel_noise_std=0.02,       # unit-vector noise
                 mag_noise_std=0.03):        # unit-vector noise
        self.rng = rng
        self.gyro_noise_std = gyro_noise_std
        self.gyro_bias_walk_std = gyro_bias_walk_std
        self.accel_noise_std = accel_noise_std
        self.mag_noise_std = mag_noise_std
        # The bias is unknown to the filter; the EKF has to estimate it.
        self.gyro_bias = rng.normal(0.0, gyro_bias_init_std, size=3)

    def read_gyro(self, w_true, dt):
        # Bias drifts as a random walk -> this is the "gyro drift"
        self.gyro_bias += self.rng.normal(0.0, self.gyro_bias_walk_std * np.sqrt(dt), size=3)
        noise = self.rng.normal(0.0, self.gyro_noise_std, size=3)
        return w_true + self.gyro_bias + noise

    def read_accel(self, q_true):
        R = quat.quat_to_dcm(q_true)
        v = R @ GRAVITY_REF + self.rng.normal(0.0, self.accel_noise_std, size=3)
        return v / np.linalg.norm(v)

    def read_mag(self, q_true):
        R = quat.quat_to_dcm(q_true)
        v = R @ MAG_REF + self.rng.normal(0.0, self.mag_noise_std, size=3)
        return v / np.linalg.norm(v)
