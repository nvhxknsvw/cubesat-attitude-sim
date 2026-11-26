"""EKF demo: how well does the filter track attitude and gyro drift?

Runs one PID-controlled slew and plots:
  1. true attitude error of the EKF estimate (deg)
  2. true vs estimated gyro bias on each axis (deg/s)
  3. the same estimate if you only integrated the raw gyro (no EKF),
     to show why the accelerometer + magnetometer updates matter
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adcs import quaternion as quat
from adcs.controllers import QuaternionPID
from adcs.dynamics import CubeSatDynamics, Disturbances
from adcs.ekf import AttitudeEKF
from adcs.sensors import GRAVITY_REF, MAG_REF, SensorModel

SEED = 7
dt, T = 0.1, 120.0
rng = np.random.default_rng(SEED)

sat = CubeSatDynamics()
q0 = quat.random_quaternion(rng)
sat.reset(q0, rng.uniform(-0.05, 0.05, size=3))
sensors = SensorModel(rng)
disturbance = Disturbances(rng)
q_start = quat.triad(sensors.read_accel(q0), sensors.read_mag(q0), GRAVITY_REF, MAG_REF)
ekf = AttitudeEKF(q_init=q_start)
q_gyro_only = q_start.copy()          # dead reckoning with the raw gyro
pid = QuaternionPID()
q_target = np.array([1.0, 0, 0, 0])

t, ekf_err, gyro_only_err, bias_true, bias_est = [], [], [], [], []
for k in range(int(T / dt)):
    gyro = sensors.read_gyro(sat.w, dt)
    ekf.predict(gyro, dt)
    ekf.update(sensors.read_accel(sat.q), sensors.read_mag(sat.q))
    q_gyro_only = quat.propagate(q_gyro_only, gyro, dt)

    u = pid(ekf.q, gyro - ekf.bias, q_target, dt)
    sat.step(u, disturbance.torque(), dt)

    t.append((k + 1) * dt)
    ekf_err.append(np.degrees(quat.angle_between(ekf.q, sat.q)))
    gyro_only_err.append(np.degrees(quat.angle_between(q_gyro_only, sat.q)))
    bias_true.append(np.degrees(sensors.gyro_bias.copy()))
    bias_est.append(np.degrees(ekf.bias.copy()))

t, bias_true, bias_est = np.array(t), np.array(bias_true), np.array(bias_est)
print(f"EKF attitude error, last 60 s: mean {np.mean(ekf_err[-600:]):.2f} deg, "
      f"max {np.max(ekf_err[-600:]):.2f} deg")
print(f"Gyro-only attitude error at {T:.0f} s: {gyro_only_err[-1]:.1f} deg")
print(f"Gyro bias error at end (deg/s): {np.round(bias_est[-1] - bias_true[-1], 3)}")

fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
axes[0].plot(t, gyro_only_err, label="gyro only (no EKF)", color="tab:gray")
axes[0].plot(t, ekf_err, label="EKF (gyro + accel + mag)", color="tab:blue")
axes[0].set_ylabel("attitude estimate error [deg]")
axes[0].set_yscale("log")
axes[0].legend()
axes[0].grid(True, which="both", alpha=0.3)
for i, name in enumerate("xyz"):
    line, = axes[1].plot(t, bias_true[:, i], "--", label=f"true bias {name}")
    axes[1].plot(t, bias_est[:, i], color=line.get_color(), label=f"EKF bias {name}")
axes[1].set_ylabel("gyro bias [deg/s]")
axes[1].set_xlabel("time [s]")
axes[1].legend(ncol=3, fontsize=8)
axes[1].grid(True, alpha=0.3)
fig.suptitle("Quaternion EKF: attitude and gyro-drift estimation")
fig.tight_layout()
fig.savefig("results/ekf_demo.png", dpi=120)
print("saved results/ekf_demo.png")
