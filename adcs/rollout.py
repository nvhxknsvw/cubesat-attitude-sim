"""Run one episode with any controller and record the history for plots."""
import numpy as np


def run_episode(env, policy, seed):
    """policy(obs, env) -> action in [-1, 1]^3.

    Using the same seed for PID and PPO gives both of them the exact same
    starting attitude, tumble rate, disturbances and sensor noise, so the
    comparison is fair.
    """
    obs, info = env.reset(seed=seed)
    log = {k: [] for k in ["t", "err_deg", "est_err_deg", "w", "h", "u",
                           "bias_true", "bias_est", "reward", "q"]}
    done = False
    k = 0
    while not done:
        action = policy(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        k += 1
        log["t"].append(k * env.dt)
        log["err_deg"].append(info["pointing_error_deg"])
        log["est_err_deg"].append(info["estimation_error_deg"])
        log["w"].append(info["w_true"])
        log["h"].append(info["h"])
        log["u"].append(info["u"])
        log["bias_true"].append(info["gyro_bias_true"])
        log["bias_est"].append(info["gyro_bias_est"])
        log["reward"].append(reward)
        log["q"].append(info["q_true"])
    out = {k: np.array(v) for k, v in log.items()}
    out["q_target"] = env.q_target.copy()
    return out


def pid_policy(pid):
    """Wrap the PID so it looks like a policy (same inputs the agent gets)."""
    def policy(obs, env):
        if env.steps == 0:
            pid.reset()
        u = pid(env.q_est, env.w_est, env.q_target, env.dt)
        return np.clip(u / env.params.max_wheel_torque, -1, 1)
    return policy


def ppo_policy(model):
    def policy(obs, env):
        action, _ = model.predict(obs, deterministic=True)
        return action
    return policy
