"""Interactive 3D visualization of the CubeSat attitude simulation.

    python visualize.py            then open http://localhost:8000

This runs the real simulation in Python (the same CubeSatAttitudeEnv,
dynamics, sensors, EKF, PID and the trained PPO model used everywhere else
in this repo) and the browser just draws it. Every animation frame the page
asks the server to advance the sim a few steps and sends back the new state.

The page (viz/index.html + viz/app.js) uses three.js for the 3D view.

Endpoints:
    GET  /api/step?n=K     advance K steps (dt = 0.1 s), return the state
    POST /api/command      change controller, target, disturbances, etc.
"""
import argparse
import json
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from adcs import quaternion as quat
from adcs.controllers import QuaternionPID
from adcs.dynamics import Disturbances
from adcs.ekf import AttitudeEKF
from adcs.env import CubeSatAttitudeEnv
from adcs.rollout import pid_policy, ppo_policy

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "results" / "ppo_cubesat.zip"
MAX_STEPS_PER_REQUEST = 50


def euler_to_quat(roll_deg, pitch_deg, yaw_deg):
    """Target attitude from yaw-pitch-roll (3-2-1) angles in degrees.

    Composes the three axis rotations (yaw about z, then pitch about the new
    y, then roll about the new x). With our convention (q maps inertial
    vectors into the body frame) this product is the attitude quaternion
    directly; tests/test_visualize.py checks it.
    """
    r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
    q = quat.multiply(
        quat.multiply(quat.from_axis_angle([0, 0, 1], y), quat.from_axis_angle([0, 1, 0], p)),
        quat.from_axis_angle([1, 0, 0], r))
    return -q if q[0] < 0 else q


class LiveSim:
    """Wraps the Gymnasium env so it can run forever and be poked by the user."""

    def __init__(self, seed=0):
        # One very long "episode" so it never truncates while you watch
        self.env = CubeSatAttitudeEnv(episode_seconds=1e9)
        self.rng = np.random.default_rng(seed)
        self.pid = QuaternionPID()
        self.policies = {"pid": pid_policy(self.pid), "off": lambda obs, env: np.zeros(3)}
        if MODEL_PATH.exists():
            from stable_baselines3 import PPO  # imported here so PID-only still works without torch
            self.policies["ppo"] = ppo_policy(PPO.load(str(MODEL_PATH)))
        self.controller = "pid"
        self.disturbance_scale = 1.0
        self.lock = threading.Lock()
        self.reset(int(self.rng.integers(1_000_000)))

    # ---------------------------------------------------------------- commands
    def reset(self, seed):
        self.obs, _ = self.env.reset(seed=seed)
        self.pid.reset()
        self.t = 0.0
        self.set_disturbance(self.disturbance_scale)

    def set_disturbance(self, scale):
        self.disturbance_scale = float(scale)
        self.env.disturbance = Disturbances(self.rng, scale=self.disturbance_scale)

    def set_target(self, q_target):
        self.env.q_target = quat.normalize(np.asarray(q_target, dtype=float))
        self.pid.reset()        # clear the integral so it doesn't carry over
        self.obs = self.env._get_obs()

    def kick(self):
        """Hit the satellite with a random tumble (like a sudden momentum dump)."""
        self.env.sat.w = self.env.sat.w + self.rng.uniform(-0.3, 0.3, size=3)

    def corrupt_ekf(self, angle_deg=40.0):
        """Throw the EKF estimate off by angle_deg to watch it re-converge."""
        axis = self.rng.normal(size=3)
        q_wrong = quat.multiply(self.env.sat.q, quat.from_axis_angle(axis, np.radians(angle_deg)))
        self.env.ekf = AttitudeEKF(q_init=q_wrong)

    def handle(self, cmd):
        with self.lock:
            action = cmd.get("action")
            if action == "controller" and cmd.get("value") in self.policies:
                self.controller = cmd["value"]
                self.pid.reset()
            elif action == "reset":
                self.reset(int(self.rng.integers(1_000_000)))
            elif action == "target_euler":
                self.set_target(euler_to_quat(cmd["roll"], cmd["pitch"], cmd["yaw"]))
            elif action == "target_random":
                self.set_target(quat.random_quaternion(self.rng))
            elif action == "kick":
                self.kick()
            elif action == "disturbance":
                self.set_disturbance(cmd["value"])
            elif action == "corrupt_ekf":
                self.corrupt_ekf()
            else:
                return {"error": f"unknown command {cmd}"}
            return self.state()

    # -------------------------------------------------------------- simulation
    def step(self, n):
        with self.lock:
            policy = self.policies[self.controller]
            trace = []     # every step, so the plots don't miss fast events
            for _ in range(n):
                action = policy(self.obs, self.env)
                self.obs, _, _, _, _ = self.env.step(action)
                self.t += self.env.dt
                trace.append(self.plot_point())
            state = self.state()
            state["trace"] = trace
            return state

    def plot_point(self):
        env = self.env
        return [round(self.t, 3), env.pointing_error_deg(),
                float(np.degrees(quat.angle_between(env.sat.q, env.q_est))),
                *(env.sat.h / env.params.max_wheel_momentum).tolist()]

    def state(self):
        env = self.env
        return {
            "t": self.t,
            "controller": self.controller,
            "controllers": list(self.policies),
            "disturbance_scale": self.disturbance_scale,
            "q_true": env.sat.q.tolist(),
            "q_est": env.q_est.tolist(),
            "q_target": env.q_target.tolist(),
            "w": env.sat.w.tolist(),
            "h_frac": (env.sat.h / env.params.max_wheel_momentum).tolist(),
            "u_frac": (env.last_u / env.params.max_wheel_torque).tolist(),
            "err_deg": env.pointing_error_deg(),
            "est_err_deg": float(np.degrees(quat.angle_between(env.sat.q, env.q_est))),
            "bias_true_dps": np.degrees(env.sensors.gyro_bias).tolist(),
            "bias_est_dps": np.degrees(env.ekf.bias).tolist(),
            "dims": env.params.size.tolist(),
        }


def make_handler(sim):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(ROOT / "viz"), **kwargs)

        def send_json(self, data, code=200):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/api/step"):
                try:
                    n = int(self.path.split("n=")[1]) if "n=" in self.path else 1
                except ValueError:
                    n = 1
                self.send_json(sim.step(max(0, min(n, MAX_STEPS_PER_REQUEST))))
            else:
                super().do_GET()

        def do_POST(self):
            if self.path == "/api/command":
                length = int(self.headers.get("Content-Length", 0))
                cmd = json.loads(self.rfile.read(length) or b"{}")
                result = sim.handle(cmd)
                self.send_json(result, 400 if "error" in result else 200)
            else:
                self.send_error(404)

        def log_message(self, *args):
            pass   # keep the terminal quiet

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    sim = LiveSim(seed=args.seed)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(sim))
    url = f"http://localhost:{args.port}"
    print(f"CubeSat visualization running at {url}  (Ctrl+C to stop)")
    if "ppo" not in sim.policies:
        print("No trained model found at results/ppo_cubesat.zip, so only PID is available.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
