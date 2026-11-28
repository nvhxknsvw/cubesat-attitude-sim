# CubeSat Attitude Simulation: Quaternion EKF + PPO vs PID

Python simulation of a 1U CubeSat pointing itself with three reaction wheels.
It has three parts:

1. **Physics**: rigid-body attitude dynamics with quaternions, reaction wheels with
   torque limits and momentum saturation, sensor noise, gyro drift, and disturbance torques.
2. **State estimation**: a quaternion Extended Kalman Filter (EKF) that fuses gyro,
   accelerometer and magnetometer readings to estimate attitude and gyro bias.
3. **Control**: a PPO reinforcement-learning controller (Stable-Baselines3 / PyTorch)
   trained in a custom Gymnasium environment, compared against a quaternion PID
   baseline on settling time, overshoot, steady-state error and control effort.

This is the software side of the AIAA SCU 1U CubeSat reaction-wheel attitude-control
project (10 x 10 x 11.35 cm, ~1.3 kg). Everything here is simulation only. No hardware has
flown or been tested with this code.

> **Note:** this repository is a rebuild. The original code was lost with my old GitHub
> account, so I rewrote it in November 2026 (with AI coding assistance). The commit
> history starts at the rebuild.

## The control loop

```
           +-----------+   gyro, accel, mag   +-----+  q_est, w_est  +------------+
  truth -> |  sensors  | -------------------> | EKF | -------------> | controller |
           +-----------+   (noise + drift)    +-----+                | PPO or PID |
                ^                                                    +------------+
                |                                                          | torque command
          +-----------+        wheel torque (after limits)          +------------+
          | dynamics  | <------------------------------------------ |   wheels   |
          +-----------+   + disturbance torque                      +------------+
```

Every 0.1 s: read sensors, run one EKF predict + update, pick a torque, step the physics.
The controller only sees the EKF estimate, never the true state.

## What is modelled

| Part | File | Model |
|---|---|---|
| Quaternion math | `adcs/quaternion.py` | scalar-first, inertial-to-body; exact propagation; TRIAD |
| Dynamics | `adcs/dynamics.py` | `I w' = -w x (I w + h) + u + tau_d`, `h' = -u`, RK4 |
| Inertia | `adcs/dynamics.py` | solid box, 1.3 kg, 10 x 10 x 11.35 cm (about 2.5e-3 kg m^2) |
| Wheels | `adcs/dynamics.py` | 1 mN m torque limit, 5 mN m s momentum limit per axis |
| Disturbances | `adcs/dynamics.py` | random constant bias torque + white noise, ~1e-6 N m |
| Gyro | `adcs/sensors.py` | white noise + bias that drifts as a random walk |
| Accel / mag | `adcs/sensors.py` | known reference directions + noise |
| EKF | `adcs/ekf.py` | 7 states: quaternion + gyro bias |
| Environment | `adcs/env.py` | Gymnasium env, randomized start attitude, rate and disturbances |
| PID | `adcs/controllers.py` | quaternion-feedback PID with anti-windup |
| Metrics | `adcs/metrics.py` | settling time, overshoot, steady-state error, control effort |

## Interactive 3D visualization

![3D visualization: PPO slewing to a new random target](results/visualization_demo.gif)

```bash
python visualize.py        # opens http://localhost:8000
```

This runs the real simulation in Python (the same environment, dynamics, sensor models,
EKF, PID and trained PPO model as above) and draws it live in the browser with three.js.
Python does all the math; the page only draws the state it gets back.

- **Solid CubeSat** is the true attitude, with the three reaction wheels spinning in
  proportion to their stored momentum. The pink arrow is the torque the wheels put on the body.
- **Dashed cyan box** is the EKF estimate, and the **dashed axes** are the target attitude.
- Switch between **PID, PPO and Off** while it's running, set the target with roll/pitch/yaw
  sliders, **kick** it into a tumble, **throw the EKF off by 40 deg** to watch it re-converge,
  and turn the disturbance torque up.
- Live plots show pointing error, EKF error and wheel momentum for the last 60 s.

It needs an internet connection the first time to load three.js from a CDN.

## How to run

```bash
pip install -r requirements.txt
python -m pytest tests          # quaternion and EKF unit tests
python run_ekf_demo.py          # EKF vs gyro-only plot -> results/ekf_demo.png
python tune_pid.py              # PID gain sweep
python train_ppo.py             # trains PPO (about 15 min on a laptop CPU)
python compare_pid_ppo.py       # PID vs PPO on 50 unseen test cases
```

## Results

All numbers come from this rebuilt code (`python compare_pid_ppo.py`), on 50 random test
cases that neither controller saw during training or tuning. Both controllers get the
same EKF estimate and face the same starting attitude, tumble rate, disturbances and
sensor noise in each case.

| Metric (median of 50 cases) | PID | PPO |
|---|---|---|
| Settling time to within 2 deg [s] | 5.9 | 12.5 |
| Overshoot past the target [deg] | 0.22 | 0.02 |
| Steady-state error, last 10 s [deg] | 0.35 | 0.40 |
| Control effort [N m s] | 0.0067 | 0.0158 |
| Cases that never settled | 0 | 0 |

**What this shows:** PPO learned to slew from any starting attitude and hold pointing
under disturbances, using only the EKF estimate, and it almost never overshoots. But the
tuned PID is still better overall: it settles about twice as fast and uses less than half
the control effort. The PPO policy keeps making small, noisy torque corrections while
holding (see the torque plot), which wastes effort. Steady-state error is about the same
for both, because it is mostly limited by the EKF's attitude estimate (about 0.3-0.5 deg).
Ideas to close the gap: penalize changes in torque between steps, train longer (the reward
was still slowly rising at 1.5M steps), or let PPO learn a correction on top of the PID.

![PID vs PPO time histories](results/comparison.png)
![Metrics over 50 test cases](results/metrics_boxplot.png)
![PPO training curve](results/training_curve.png)

**EKF:** after converging, the EKF keeps attitude error to about 0.4 deg and tracks the
drifting gyro bias, while integrating the raw gyro alone drifts to about 50 deg in two
minutes (`python run_ekf_demo.py`).

![EKF demo](results/ekf_demo.png)

## Design choices and limitations

- **Accelerometer as a reference sensor.** On the ground test bench (air bearing,
  Helmholtz cage) the accelerometer sees gravity, so it gives a second known direction
  next to the magnetic field. In orbit an accelerometer reads almost zero because the
  spacecraft is in free fall, so a flight version would use the sun sensors there instead.
  The EKF code doesn't change, only the reference vector.
- **EKF starting point.** An EKF can diverge if it starts very far from the truth
  (the linearization is bad at ~180 deg error). The environment starts it from a TRIAD
  solution built from the first accelerometer and magnetometer readings.
- **Additive quaternion EKF.** The filter corrects the 4 quaternion numbers directly and
  then re-normalizes. A multiplicative EKF (MEKF), which estimates a 3-number error angle,
  is the more rigorous approach and would be the next step.
- **Measurement Jacobian** is computed with finite differences and checked against the
  hand-derived version in `tests/test_ekf.py`.
- **Disturbances** are a simple random model, not physics-based gravity gradient, drag
  or solar pressure, and the inertia is a uniform-box estimate. Both would come from the
  orbit and the CAD model in a real design.
- **Three wheels** (one per axis) are modelled so the agent controls full 3-axis attitude.
  The first hardware demonstrator plans one wheel for single-axis control.

## Repository layout

```
adcs/                 simulation package
tests/                pytest unit tests
run_ekf_demo.py       EKF demo and plot
tune_pid.py           PID gain sweep
train_ppo.py          PPO training
compare_pid_ppo.py    PPO vs PID evaluation and plots
visualize.py          interactive 3D visualization server
viz/                  3D page (three.js)
results/              plots, metrics.csv, trained model
```
