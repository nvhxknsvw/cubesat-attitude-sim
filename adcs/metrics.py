"""Performance metrics used to compare PPO with the PID baseline.

All take time histories from one episode:
    t        - time [s]
    err_deg  - true pointing error [deg]
    q_hist   - true attitude quaternions, shape (N, 4)
    u        - applied torque, shape (N, 3) [N m]
"""
import numpy as np

from . import quaternion as quat

SETTLE_THRESHOLD_DEG = 2.0


def settling_time(t, err_deg, threshold=SETTLE_THRESHOLD_DEG):
    """First time after which the error stays below the threshold for good.
    Returns nan if it never settles."""
    outside = np.where(err_deg >= threshold)[0]
    if len(outside) == 0:
        return t[0]
    last_outside = outside[-1]
    if last_outside == len(t) - 1:
        return np.nan
    return t[last_outside + 1]


def overshoot(q_hist, q_target):
    """How far the spacecraft swings past the target [deg].

    Take the error rotation (as an angle-axis vector) at the start of the
    slew. As the satellite turns, project the error onto that starting axis:
    positive = still short of the target, negative = it went past it.
    Overshoot is the most negative value (0 if it never goes past).
    """
    errs = np.array([2 * quat.error_quaternion(q_target, q)[1:] for q in q_hist])
    axis = errs[0] / np.linalg.norm(errs[0])
    along_axis = errs @ axis                 # about the error angle in rad
    return float(max(0.0, -np.degrees(np.min(along_axis))))


def steady_state_error(t, err_deg, last_seconds=10.0):
    """Mean pointing error over the last part of the episode (disturbance
    rejection: the disturbance torques are always on)."""
    mask = t >= t[-1] - last_seconds
    return float(np.mean(err_deg[mask]))


def control_effort(t, u):
    """Total torque impulse  sum(|u|) * dt  [N m s]."""
    dt = t[1] - t[0]
    return float(np.sum(np.abs(u)) * dt)


def summarize(t, err_deg, u, q_hist, q_target):
    return {
        "settling_time_s": settling_time(t, err_deg),
        "overshoot_deg": overshoot(q_hist, q_target),
        "steady_state_error_deg": steady_state_error(t, err_deg),
        "control_effort_Nms": control_effort(t, u),
    }
