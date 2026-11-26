"""Hand-tuning the PID baseline.

Starting point from linear theory: for small angles the error-quaternion
vector is about half the angle, so  I * theta'' = -(Kp/2) theta - Kd theta'.
    natural frequency  wn   = sqrt(Kp / (2 I))
    damping ratio      zeta = Kd / (2 I wn)
I picked wn around 1 rad/s and zeta around 0.9, then tried a few gains
nearby on the same random cases and kept the best trade-off between
settling time, overshoot and control effort.
"""
import numpy as np

from adcs.controllers import QuaternionPID
from adcs.env import CubeSatAttitudeEnv
from adcs.metrics import summarize
from adcs.rollout import pid_policy, run_episode

I = 2.5e-3
candidates = []
for wn in [0.6, 1.0, 1.4]:
    for zeta in [0.7, 0.9, 1.2]:
        kp = 2 * I * wn**2
        kd = 2 * zeta * wn * I
        candidates.append((wn, zeta, kp, kd))

env = CubeSatAttitudeEnv()
seeds = range(1000, 1010)
print(f"{'wn':>4} {'zeta':>5} {'Kp':>9} {'Kd':>9} | {'settle s':>8} {'overshoot':>9} {'ss err':>7} {'effort':>8}")
for wn, zeta, kp, kd in candidates:
    pid = QuaternionPID(kp=kp, ki=kp / 200, kd=kd)
    results = []
    for s in seeds:
        log = run_episode(env, pid_policy(pid), s)
        results.append(summarize(log["t"], log["err_deg"], log["u"], log["q"], log["q_target"]))
    mean = {k: np.nanmean([r[k] for r in results]) for k in results[0]}
    print(f"{wn:4.1f} {zeta:5.1f} {kp:9.2e} {kd:9.2e} | {mean['settling_time_s']:8.1f} "
          f"{mean['overshoot_deg']:9.2f} {mean['steady_state_error_deg']:7.3f} "
          f"{mean['control_effort_Nms']:8.4f}")
