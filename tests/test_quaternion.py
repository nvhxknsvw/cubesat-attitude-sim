import numpy as np

from adcs import quaternion as quat


def test_dcm_matches_quaternion_rotation():
    # Rotating a vector with the DCM should match q* v q (frame rotation)
    rng = np.random.default_rng(0)
    q = quat.random_quaternion(rng)
    v = rng.normal(size=3)
    v_q = quat.multiply(quat.multiply(quat.conjugate(q), np.concatenate(([0], v))), q)[1:]
    assert np.allclose(quat.quat_to_dcm(q) @ v, v_q)


def test_propagate_keeps_unit_norm_and_matches_axis_angle():
    q = np.array([1.0, 0, 0, 0])
    w = np.array([0.0, 0.0, 0.2])       # 0.2 rad/s about z
    for _ in range(100):
        q = quat.propagate(q, w, 0.1)   # 10 s -> 2 rad
    assert abs(np.linalg.norm(q) - 1) < 1e-12
    assert np.isclose(quat.angle_between(q, quat.from_axis_angle([0, 0, 1], 2.0)), 0, atol=1e-9)


def test_error_quaternion_is_identity_on_target():
    q = quat.from_axis_angle([1, 2, 3], 0.7)
    assert np.allclose(quat.error_quaternion(q, q), [1, 0, 0, 0])


def test_dcm_to_quat_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = quat.random_quaternion(rng)
        assert np.allclose(quat.dcm_to_quat(quat.quat_to_dcm(q)), q)
