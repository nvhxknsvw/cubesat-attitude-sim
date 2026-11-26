"""Custom Gymnasium environment: point a 1U CubeSat with 3 reaction wheels.

Closed loop each step (dt = 0.1 s):
    sensors -> EKF (attitude + gyro bias) -> controller -> wheels -> dynamics

Observation (10 numbers, all roughly in [-1, 1]):
    [0:3]  vector part of the error quaternion (estimated attitude -> target)
    [3]    scalar part of the error quaternion
    [4:7]  estimated body rate / MAX_RATE_OBS
    [7:10] wheel momentum / max wheel momentum
Action (3 numbers in [-1, 1]):
    commanded body torque on each axis, scaled by the max wheel torque.

The agent only sees the EKF estimate, not the true state, which is what a
real flight computer would have. Set use_ekf=False to give it the true state
(useful for debugging).
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import quaternion as quat
from .dynamics import CubeSatDynamics, CubeSatParams, Disturbances
from .ekf import AttitudeEKF
from .sensors import GRAVITY_REF, MAG_REF, SensorModel

MAX_RATE_OBS = 0.5          # rad/s used to scale the rate observation
SETTLE_THRESHOLD_DEG = 2.0  # "on target" if pointing error is below this


class CubeSatAttitudeEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dt=0.1, episode_seconds=60.0, use_ekf=True,
                 max_initial_rate=0.1, disturbance_scale_range=(0.5, 2.0),
                 randomize_target=False):
        super().__init__()
        self.dt = dt
        self.max_steps = int(episode_seconds / dt)
        self.use_ekf = use_ekf
        self.max_initial_rate = max_initial_rate
        self.disturbance_scale_range = disturbance_scale_range
        self.randomize_target = randomize_target

        self.params = CubeSatParams()
        self.sat = CubeSatDynamics(self.params)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(10,), dtype=np.float32)

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random

        # Domain randomization: random start attitude, tumble rate and
        # disturbance strength every episode so the policy generalizes.
        q0 = quat.random_quaternion(rng)
        w0 = rng.uniform(-self.max_initial_rate, self.max_initial_rate, size=3)
        self.sat.reset(q0, w0)
        self.q_target = quat.random_quaternion(rng) if self.randomize_target \
            else np.array([1.0, 0.0, 0.0, 0.0])

        scale = rng.uniform(*self.disturbance_scale_range)
        self.disturbance = Disturbances(rng, scale=scale)
        self.sensors = SensorModel(rng)

        # Start the EKF from a TRIAD solution using the first accel + mag reading
        q_init = quat.triad(self.sensors.read_accel(q0), self.sensors.read_mag(q0),
                            GRAVITY_REF, MAG_REF)
        self.ekf = AttitudeEKF(q_init=q_init)

        self.steps = 0
        self.last_u = np.zeros(3)
        self._estimate(np.zeros(3))
        return self._get_obs(), self._info()

    def _estimate(self, u_applied):
        """Read sensors and run one EKF cycle. Sets self.q_est and self.w_est."""
        gyro = self.sensors.read_gyro(self.sat.w, self.dt)
        if self.use_ekf:
            self.ekf.predict(gyro, self.dt)
            self.ekf.update(self.sensors.read_accel(self.sat.q),
                            self.sensors.read_mag(self.sat.q))
            self.q_est = self.ekf.q.copy()
            self.w_est = gyro - self.ekf.bias
        else:
            self.q_est = self.sat.q.copy()
            self.w_est = self.sat.w.copy()

    def _get_obs(self):
        q_err = quat.error_quaternion(self.q_target, self.q_est)
        obs = np.concatenate((
            q_err[1:],
            [q_err[0]],
            np.clip(self.w_est / MAX_RATE_OBS, -5, 5),
            self.sat.h / self.params.max_wheel_momentum,   # wheel tachometers are accurate
        ))
        return obs.astype(np.float32)

    def pointing_error_deg(self):
        """True pointing error (what we grade on, not what the EKF thinks)."""
        return np.degrees(quat.angle_between(self.sat.q, self.q_target))

    def _info(self):
        return {
            "pointing_error_deg": self.pointing_error_deg(),
            "estimation_error_deg": np.degrees(quat.angle_between(self.sat.q, self.q_est)),
            "q_true": self.sat.q.copy(),
            "q_est": self.q_est.copy(),
            "w_true": self.sat.w.copy(),
            "h": self.sat.h.copy(),
            "u": self.last_u.copy(),
            "gyro_bias_true": self.sensors.gyro_bias.copy(),
            "gyro_bias_est": self.ekf.bias.copy(),
        }

    # ------------------------------------------------------------------
    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        u_cmd = action * self.params.max_wheel_torque
        self.last_u = self.sat.step(u_cmd, self.disturbance.torque(), self.dt)
        self._estimate(self.last_u)
        self.steps += 1

        reward = self._reward(action)
        truncated = self.steps >= self.max_steps
        return self._get_obs(), reward, False, truncated, self._info()

    def _reward(self, action):
        """Reward shaping (tuned by trial and error):
        - main term: pointing error, scaled so 180 deg -> -1 per step
        - small penalty on body rate, so it doesn't swing past the target
        - small penalty on torque, so it doesn't waste wheel effort / chatter
        - bonus for being inside the 2 deg window
        Uses the EKF estimate, since that's all the spacecraft would know.
        """
        err = quat.angle_between(self.q_est, self.q_target)
        rate = np.linalg.norm(self.w_est)
        r = -err / np.pi - 0.1 * rate - 0.01 * float(np.sum(action**2))
        if np.degrees(err) < SETTLE_THRESHOLD_DEG:
            r += 0.1
        return r
