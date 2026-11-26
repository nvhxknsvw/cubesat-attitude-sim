"""Rigid-body attitude dynamics of a 1U CubeSat with reaction wheels.

State:
    q  - attitude quaternion (inertial -> body), scalar first
    w  - body angular rate [rad/s]
    h  - reaction wheel angular momentum along each body axis [N m s]

Equations (Euler's equation with wheels):
    I w_dot = -w x (I w + h) + u + tau_dist
    h_dot   = -u
where u is the torque the wheels put on the spacecraft body. The wheels
get the equal and opposite torque, which is why h_dot = -u.
"""
import numpy as np

from . import quaternion as quat


class CubeSatParams:
    """Physical numbers for the 1U CubeSat.

    Size and mass match the AIAA SCU 1U design (10 x 10 x 11.35 cm, ~1.3 kg).
    The inertia uses the solid-box formula I = m (a^2 + b^2) / 12, which is a
    rough first estimate; the real value would come from the CAD model.
    Wheel limits are typical numbers for small CubeSat reaction wheels.
    """

    def __init__(self):
        self.mass = 1.3                      # kg
        self.size = np.array([0.10, 0.10, 0.1135])   # m (x, y, z)
        a, b, c = self.size
        self.inertia = np.diag([
            self.mass * (b**2 + c**2) / 12,
            self.mass * (a**2 + c**2) / 12,
            self.mass * (a**2 + b**2) / 12,
        ])                                   # kg m^2, about 2.5e-3
        self.inertia_inv = np.linalg.inv(self.inertia)

        self.max_wheel_torque = 1.0e-3       # N m per wheel
        self.max_wheel_momentum = 5.0e-3     # N m s per wheel (saturation)


class Disturbances:
    """Simple external disturbance torque model.

    Real disturbances on a CubeSat in LEO (aerodynamic drag, residual
    magnetic dipole, solar pressure, gravity gradient) are on the order of
    1e-7 to 1e-6 N m. Here they are modelled as:
        - a constant bias torque, drawn randomly at the start of each run
        - plus white noise each time step
    'scale' lets the environment make disturbances bigger or smaller for
    domain randomization.
    """

    def __init__(self, rng, scale=1.0, bias_std=5e-6, noise_std=2e-6):
        self.rng = rng
        self.bias = rng.normal(0.0, bias_std * scale, size=3)
        self.noise_std = noise_std * scale

    def torque(self):
        return self.bias + self.rng.normal(0.0, self.noise_std, size=3)


class CubeSatDynamics:
    def __init__(self, params=None):
        self.p = params if params is not None else CubeSatParams()
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.w = np.zeros(3)
        self.h = np.zeros(3)

    def reset(self, q0, w0, h0=None):
        self.q = quat.normalize(np.array(q0, dtype=float))
        self.w = np.array(w0, dtype=float)
        self.h = np.zeros(3) if h0 is None else np.array(h0, dtype=float)

    def apply_wheel_limits(self, u_cmd, dt):
        """Turn a commanded body torque into what the wheels can really do.

        1. Torque limit: each wheel motor can only push so hard.
        2. Momentum (speed) saturation: a wheel that is already spinning at
           its max speed cannot speed up any more in that direction, so it
           cannot keep producing torque that way.
        """
        u = np.clip(u_cmd, -self.p.max_wheel_torque, self.p.max_wheel_torque)
        h_next = self.h - u * dt
        h_max = self.p.max_wheel_momentum
        for i in range(3):
            if h_next[i] > h_max:
                u[i] = (self.h[i] - h_max) / dt
            elif h_next[i] < -h_max:
                u[i] = (self.h[i] + h_max) / dt
        return u

    def derivatives(self, w, h, u, tau_dist):
        I, I_inv = self.p.inertia, self.p.inertia_inv
        w_dot = I_inv @ (-np.cross(w, I @ w + h) + u + tau_dist)
        h_dot = -u
        return w_dot, h_dot

    def step(self, u_cmd, tau_dist, dt):
        """Advance the true state by dt. Returns the torque actually applied."""
        u = self.apply_wheel_limits(u_cmd, dt)

        # RK4 for the rate and wheel momentum (u and tau held constant over dt)
        w, h = self.w, self.h
        k1w, k1h = self.derivatives(w, h, u, tau_dist)
        k2w, k2h = self.derivatives(w + 0.5 * dt * k1w, h + 0.5 * dt * k1h, u, tau_dist)
        k3w, k3h = self.derivatives(w + 0.5 * dt * k2w, h + 0.5 * dt * k2h, u, tau_dist)
        k4w, k4h = self.derivatives(w + dt * k3w, h + dt * k3h, u, tau_dist)
        w_new = w + dt / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
        h_new = h + dt / 6 * (k1h + 2 * k2h + 2 * k3h + k4h)

        # Attitude: integrate with the average rate over the step
        self.q = quat.propagate(self.q, 0.5 * (w + w_new), dt)
        self.w = w_new
        self.h = h_new
        return u
