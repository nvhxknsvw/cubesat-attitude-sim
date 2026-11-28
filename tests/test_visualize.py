import numpy as np

from adcs import quaternion as quat
from visualize import LiveSim, euler_to_quat


def body_axis_in_inertial(q, i):
    # columns of R^T = rows of R: where body axis i points in the inertial frame
    return quat.quat_to_dcm(q)[i]


def test_yaw_90_points_body_x_along_inertial_y():
    q = euler_to_quat(0, 0, 90)
    assert np.allclose(body_axis_in_inertial(q, 0), [0, 1, 0], atol=1e-12)


def test_pitch_90_points_body_x_down_along_minus_z():
    q = euler_to_quat(0, 90, 0)
    assert np.allclose(body_axis_in_inertial(q, 0), [0, 0, -1], atol=1e-12)


def test_live_sim_pid_reaches_target_and_commands_work():
    sim = LiveSim(seed=3)
    sim.handle({"action": "controller", "value": "pid"})
    sim.handle({"action": "target_euler", "roll": 30, "pitch": -20, "yaw": 120})
    for _ in range(12):
        state = sim.step(50)            # 60 s total
    assert state["err_deg"] < 2.0
    for cmd in [{"action": "kick"}, {"action": "corrupt_ekf"}, {"action": "target_random"},
                {"action": "disturbance", "value": 3.0}, {"action": "reset"}]:
        assert "error" not in sim.handle(cmd)
    assert "error" in sim.handle({"action": "nonsense"})
