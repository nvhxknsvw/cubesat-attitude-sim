"""Compare the trained PPO controller with the PID baseline.

Both controllers are run on the same 50 test cases (same seeds -> same
initial attitude, tumble rate, disturbances and sensor noise). Neither saw
these seeds during training or tuning. Both get the EKF estimate, not the
true state.

Outputs:
    results/metrics.csv           per-case metrics
    results/comparison.png        error / rate / torque / wheel momentum for one case
    results/metrics_boxplot.png   metric distributions over all cases
    results/training_curve.png    PPO episode reward during training
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from adcs.controllers import QuaternionPID
from adcs.env import CubeSatAttitudeEnv
from adcs.metrics import summarize
from adcs.rollout import pid_policy, ppo_policy, run_episode

TEST_SEEDS = range(5000, 5050)
EXAMPLE_SEED = 5000

env = CubeSatAttitudeEnv()
model = PPO.load("results/ppo_cubesat")
controllers = {"PID": pid_policy(QuaternionPID()), "PPO": ppo_policy(model)}

rows, examples = [], {}
for name, policy in controllers.items():
    for seed in TEST_SEEDS:
        log = run_episode(env, policy, seed)
        m = summarize(log["t"], log["err_deg"], log["u"], log["q"], log["q_target"])
        m.update(controller=name, seed=seed, total_reward=float(np.sum(log["reward"])))
        rows.append(m)
        if seed == EXAMPLE_SEED:
            examples[name] = log

keys = ["controller", "seed", "settling_time_s", "overshoot_deg",
        "steady_state_error_deg", "control_effort_Nms", "total_reward"]
with open("results/metrics.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)

# ---- summary table ------------------------------------------------------
metric_names = keys[2:]
print(f"{'metric':<24}{'PID median':>12}{'PPO median':>12}")
for k in metric_names:
    vals = {c: np.array([r[k] for r in rows if r["controller"] == c]) for c in controllers}
    print(f"{k:<24}{np.nanmedian(vals['PID']):12.4g}{np.nanmedian(vals['PPO']):12.4g}")
for c in controllers:
    n_fail = sum(1 for r in rows if r["controller"] == c and np.isnan(r["settling_time_s"]))
    print(f"{c}: {n_fail} of {len(TEST_SEEDS)} cases never settled within 2 deg")

# ---- time histories for one case ----------------------------------------
fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
for name, log in examples.items():
    axes[0].plot(log["t"], log["err_deg"], label=name)
    axes[1].plot(log["t"], np.degrees(np.linalg.norm(log["w"], axis=1)), label=name)
    axes[2].plot(log["t"], 1e3 * np.linalg.norm(log["u"], axis=1), label=name)
    axes[3].plot(log["t"], 1e3 * np.max(np.abs(log["h"]), axis=1), label=name)
axes[0].set_ylabel("pointing error [deg]")
axes[0].set_yscale("log")
axes[0].axhline(2.0, color="k", ls=":", lw=1)
axes[1].set_ylabel("|body rate| [deg/s]")
axes[2].set_ylabel("|torque| [mN m]")
axes[3].set_ylabel("max wheel momentum [mN m s]")
axes[3].axhline(1e3 * env.params.max_wheel_momentum, color="k", ls=":", lw=1)
axes[3].set_xlabel("time [s]")
for ax in axes:
    ax.grid(True, alpha=0.3)
    ax.legend()
fig.suptitle(f"PID vs PPO, test case seed {EXAMPLE_SEED}")
fig.tight_layout()
fig.savefig("results/comparison.png", dpi=120)

# ---- metric distributions -----------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
labels = {"settling_time_s": "settling time [s]", "overshoot_deg": "overshoot [deg]",
          "steady_state_error_deg": "steady-state error [deg]",
          "control_effort_Nms": "control effort [N m s]"}
for ax, (k, label) in zip(axes, labels.items()):
    data = [[r[k] for r in rows if r["controller"] == c and not np.isnan(r[k])] for c in controllers]
    ax.boxplot(data)
    ax.set_xticks([1, 2], list(controllers))
    ax.set_title(label, fontsize=10)
    ax.grid(True, alpha=0.3)
fig.suptitle(f"{len(TEST_SEEDS)} randomized test cases")
fig.tight_layout()
fig.savefig("results/metrics_boxplot.png", dpi=120)

# ---- training curve -----------------------------------------------------
rewards = np.load("results/episode_rewards.npy")
window = 50
smooth = np.convolve(rewards, np.ones(window) / window, mode="valid")
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(rewards, alpha=0.25, label="episode reward")
ax.plot(np.arange(window - 1, len(rewards)), smooth, label=f"{window}-episode average")
ax.set_xlabel("episode")
ax.set_ylabel("total episode reward")
ax.set_title("PPO training")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("results/training_curve.png", dpi=120)
print("saved results/metrics.csv and plots in results/")
