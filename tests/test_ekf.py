import numpy as np

from adcs import quaternion as quat
from adcs.dynamics import CubeSatDynamics
from adcs.ekf import AttitudeEKF, measurement_model, numerical_jacobian, xi_matrix
from adcs.sensors import GRAVITY_REF, MAG_REF, SensorModel


def test_xi_matrix_matches_omega_matrix():
    rng = np.random.default_rng(0)
    q, w = quat.random_quaternion(rng), rng.normal(size=3)
    assert np.allclose(quat.omega_matrix(w) @ q, xi_matrix(q) @ w)


def test_numerical_jacobian_matches_analytic():
    # Analytic derivative of R(q) v with respect to q, written out by hand
    rng = np.random.default_rng(1)
    q = quat.random_quaternion(rng)
    q0, q1, q2, q3 = q
    v = GRAVITY_REF
    qv = np.array([q1, q2, q3])
    # R(q) v = (q0^2 - |qv|^2) v + 2 (qv.v) qv - 2 q0 (qv x v)
    d_dq0 = 2 * q0 * v - 2 * np.cross(qv, v)
    d_dqv = (-2 * np.outer(v, qv) + 2 * (np.outer(qv, v) + np.dot(qv, v) * np.eye(3))
             + 2 * q0 * quat.skew(v))
    analytic = np.column_stack((d_dq0, d_dqv))
    numeric = numerical_jacobian(measurement_model, q)[:3]
    assert np.allclose(analytic, numeric, atol=1e-6)


def test_ekf_converges_and_learns_gyro_bias():
    rng = np.random.default_rng(2)
    sat = CubeSatDynamics()
    q_true = quat.random_quaternion(rng)
    sat.reset(q_true, [0.02, -0.03, 0.01])
    sensors = SensorModel(rng)
    # Start the filter 30 deg off. (An EKF started ~180 deg off can fail
    # because the linearization is bad that far out; the env avoids that by
    # starting from a TRIAD solution.)
    q_guess = quat.multiply(q_true, quat.from_axis_angle([1, 1, 0], np.radians(30)))
    ekf = AttitudeEKF(q_init=q_guess)
    dt = 0.1
    for _ in range(1200):                  # 2 minutes, no control
        sat.step(np.zeros(3), np.zeros(3), dt)
        ekf.predict(sensors.read_gyro(sat.w, dt), dt)
        ekf.update(sensors.read_accel(sat.q), sensors.read_mag(sat.q))
    assert np.degrees(quat.angle_between(ekf.q, sat.q)) < 2.0
    assert np.all(np.abs(ekf.bias - sensors.gyro_bias) < 2e-3)
