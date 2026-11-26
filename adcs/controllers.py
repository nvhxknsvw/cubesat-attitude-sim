"""Classical PID attitude controller used as the baseline for PPO.

Quaternion-feedback PID (a standard spacecraft control law):
    u = Kp * e + Ki * integral(e) - Kd * w
where e is the vector part of the error quaternion (about sin(angle/2) *
axis, so roughly half the error angle for small errors) and w is the body
rate. Using -Kd * w instead of the derivative of e is the usual trick: it
is the same thing near the target and doesn't amplify noise as much.
"""
import numpy as np

from . import quaternion as quat


class QuaternionPID:
    def __init__(self, kp=5.0e-3, ki=2.5e-5, kd=4.5e-3, integral_limit=0.5):
        # Gains from tune_pid.py (wn = 1 rad/s, zeta = 0.9) for the 1U inertia
        # (~2.5e-3 kg m^2) and 1 mN m wheels: fast, but not so aggressive
        # that the wheels sit at their torque limit for the whole slew.
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral_limit = integral_limit
        self.integral = np.zeros(3)

    def reset(self):
        self.integral = np.zeros(3)

    def __call__(self, q_est, w_est, q_target, dt):
        q_err = quat.error_quaternion(q_target, q_est)
        e = q_err[1:]
        # Integral only near the target, so it doesn't wind up during the slew
        if np.linalg.norm(e) < 0.1:
            self.integral = np.clip(self.integral + e * dt,
                                    -self.integral_limit, self.integral_limit)
        return self.kp * e + self.ki * self.integral - self.kd * w_est
