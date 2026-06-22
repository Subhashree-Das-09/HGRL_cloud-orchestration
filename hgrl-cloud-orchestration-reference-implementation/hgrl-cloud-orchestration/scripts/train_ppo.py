"""
train_ppo.py
------------
Trains two PPO agents on the KubernetesAutoScalingEnv:
  1. RL-only      : human_guidance disabled (no reward shaping, no
                     safety intervention)
  2. HGRL (Hybrid): human_guidance enabled (reward shaping +
                     safety intervention), matching Section 6.4's
                     description of the human-guided case study.

Saves both trained models to results/ for use by evaluate.py.

Hyperparameters (documented here for the Reproducibility section,
Section 6.6, of the chapter):
  policy network   : MLP, 2 hidden layers x 256 units (Stable-Baselines3 default
                     architecture for Discrete action spaces, ReLU activation)
  learning_rate    : 3e-4
  gamma            : 0.97
  clip_range (eps) : 0.2
  batch_size       : 64
  n_steps          : 1024 (rollout buffer size per update)
  total_timesteps  : 200,000 per agent (~139 simulated episodes of 1440
                     steps each)
"""

import json
import sys
import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "env"))
from k8s_autoscale_env import KubernetesAutoScalingEnv

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "workload_trace.json")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

PPO_KWARGS = dict(
    learning_rate=3e-4,
    gamma=0.97,
    clip_range=0.2,
    batch_size=64,
    n_steps=1024,
    policy_kwargs=dict(net_arch=[256, 256]),
    verbose=0,
)

TOTAL_TIMESTEPS = 200_000


def make_env(trace, human_guidance, seed):
    def _init():
        return KubernetesAutoScalingEnv(
            trace, human_guidance=human_guidance, seed=seed,
            episode_length=1440
        )
    return _init


def train_agent(trace, human_guidance, seed, label):
    env = DummyVecEnv([make_env(trace, human_guidance, seed)])
    model = PPO("MlpPolicy", env, seed=seed, **PPO_KWARGS)
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    out_path = os.path.join(RESULTS_DIR, f"ppo_{label}_seed{seed}.zip")
    model.save(out_path)
    print(f"[{label}] seed={seed} trained, saved to {out_path}")
    return out_path


if __name__ == "__main__":
    with open(DATA_PATH) as f:
        data = json.load(f)
    trace = np.array(data["trace_rps"])

    os.makedirs(RESULTS_DIR, exist_ok=True)

    seed = 0  # single training seed; evaluation uses multiple eval seeds (see evaluate.py)

    print("Training RL-only agent (no human guidance hooks)...")
    train_agent(trace, human_guidance={}, seed=seed, label="rlonly")

    print("Training HGRL agent (reward shaping + safety intervention)...")
    train_agent(
        trace,
        human_guidance={"reward_shaping": True, "safety_intervention": True},
        seed=seed, label="hgrl"
    )

    print("Done.")
