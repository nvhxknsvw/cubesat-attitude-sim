"""Train a PPO attitude controller with Stable-Baselines3.

Every episode starts from a random attitude, a random tumble rate and a
random disturbance strength (domain randomization), so the policy has to
work for all of them instead of memorizing one case.

Usage:
    python train_ppo.py                 # default 1.5M steps
    python train_ppo.py --steps 200000  # quick run
"""
import argparse

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from adcs.env import CubeSatAttitudeEnv


class RewardLogger(BaseCallback):
    """Saves the total reward of each finished episode, for the learning curve."""

    def __init__(self):
        super().__init__()
        self.episode_rewards = []

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.episode_rewards.append(info["episode"]["r"])
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1_500_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = make_vec_env(CubeSatAttitudeEnv, n_envs=8, seed=args.seed)
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=1024,            # per env -> 8192 samples per update
        batch_size=512,
        n_epochs=10,
        gamma=0.99,              # ~10 s horizon at dt = 0.1 s
        gae_lambda=0.95,
        learning_rate=3e-4,
        ent_coef=0.0,
        clip_range=0.2,
        policy_kwargs=dict(net_arch=[64, 64]),
        seed=args.seed,
        verbose=1,
    )
    logger = RewardLogger()
    model.learn(total_timesteps=args.steps, callback=logger)
    model.save("results/ppo_cubesat")
    np.save("results/episode_rewards.npy", np.array(logger.episode_rewards))
    print("saved results/ppo_cubesat.zip and results/episode_rewards.npy")


if __name__ == "__main__":
    main()
