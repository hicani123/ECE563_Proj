"""
PPO Policy Training Script for Highway Driving Controller
ECE 563: Hybrid Control Systems
"""

import json

from ppo_trainer import PPOTrainer
from highway_driving_env import HighwayDrivingEnv
from plot_results import plot_training_curves, set_style
from paths import CHECKPOINT_DIR, RESULTS_DIR

TOTAL_TIMESTEPS = 200_000


def main():
    print("=" * 60)
    print("  ECE 563: Training End-to-End PPO Autonomous Driving Policy")
    print("=" * 60)

    env = HighwayDrivingEnv(dt=0.05, episode_duration=8.0, v_des=22.0)
    trainer = PPOTrainer(
        env=env,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=1e-3,
        seed=0
    )

    history = trainer.train(
        total_timesteps=TOTAL_TIMESTEPS,
        rollout_steps=2048,
        batch_size=64,
        n_epochs=10,
        checkpoint_dir=CHECKPOINT_DIR
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    set_style()
    plot_training_curves()


if __name__ == "__main__":
    main()
