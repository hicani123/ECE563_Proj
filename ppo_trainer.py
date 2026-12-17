import copy
import os
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ppo_network import ActorCritic, load_policy
from highway_driving_env import HighwayDrivingEnv
from paths import CHECKPOINT_DIR
from robustness import STLMonitor


class RolloutBuffer:
    """Stores experience tuples during policy rollout (raw, pre-clip actions)."""
    def __init__(self, buffer_size: int, obs_dim: int = 6, act_dim: int = 2):
        self.buffer_size = buffer_size
        self.obs = np.zeros((buffer_size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, act_dim), dtype=np.float32)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=np.float32)
        self.values = np.zeros(buffer_size, dtype=np.float32)
        self.log_probs = np.zeros(buffer_size, dtype=np.float32)
        self.returns = np.zeros(buffer_size, dtype=np.float32)
        self.advantages = np.zeros(buffer_size, dtype=np.float32)
        self.ptr = 0

    def reset(self):
        self.ptr = 0

    def add(self, obs, action, reward, done, value, log_prob):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.ptr += 1

    def compute_gae(self, last_val: float, gamma: float = 0.99, gae_lambda: float = 0.95):
        """Computes Generalized Advantage Estimation (GAE). ``dones[t]`` marks the end of an episode after step t."""
        assert self.ptr == self.buffer_size, "rollout buffer is not full"
        last_gae_lam = 0.0
        for t in reversed(range(self.buffer_size)):
            next_val = last_val if t == self.buffer_size - 1 else self.values[t + 1]
            next_non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[t] = last_gae_lam
        self.returns = self.advantages + self.values


class PPOTrainer:
    """PPO Training and Evaluation Manager."""
    def __init__(self,
                 env: HighwayDrivingEnv,
                 lr: float = 3e-4,
                 gamma: float = 0.99,
                 gae_lambda: float = 0.95,
                 clip_eps: float = 0.2,
                 vf_coef: float = 0.5,
                 ent_coef: float = 0.0,
                 max_grad_norm: float = 0.5,
                 seed: int = 0,
                 eval_env: Optional[HighwayDrivingEnv] = None,
                 disturbance_sampler: Optional[Callable[[np.random.Generator], Dict[str, float]]] = None,
                 eval_configs: Optional[List[Dict[str, float]]] = None):
        self.env = env
        self.eval_env = eval_env if eval_env is not None else copy.deepcopy(env)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm

        self.seed = seed
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        self.policy = ActorCritic(obs_dim=6, act_dim=2)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.monitor = STLMonitor(tau_headway=env.tau_headway, d_min=env.d_min, v_des=env.v_des)

        self._disturbance_sampler = disturbance_sampler
        self._eval_configs = eval_configs if eval_configs is not None else self._make_eval_configs(n=10)

    def _sample_train_disturbance(self) -> Dict[str, float]:
        """Nominal driving + moderate lead braking (no cut-ins, dry road) for baseline PPO."""
        if self._disturbance_sampler is not None:
            return self._disturbance_sampler(self.rng)
        braking = self.rng.random() < 0.65
        return {
            "x0_lead": float(self.rng.uniform(28.0, 48.0)),
            "y0_lead": 0.0,
            "v0_lead": float(self.rng.uniform(16.0, 24.0)),
            "v0_ego": float(self.rng.uniform(18.0, 23.0)),
            "t_cut_in": 999.0,
            "duration_cut_in": 2.5,
            "y_target": 0.0,
            "t_brake": float(self.rng.uniform(1.0, 4.5)) if braking else 999.0,
            "a_brake": float(self.rng.uniform(-4.5, -1.0)) if braking else 0.0,
            "mu_road": 1.0,
        }

    def _make_eval_configs(self, n: int) -> List[Dict[str, float]]:
        rng = np.random.default_rng(self.seed + 1000)
        configs = []
        for i in range(n):
            braking = (i % 2 == 1)
            configs.append({
                "x0_lead": float(rng.uniform(34.0, 44.0)),
                "y0_lead": 0.0,
                "v0_lead": float(rng.uniform(19.0, 23.0)),
                "v0_ego": 20.0,
                "t_cut_in": 999.0,
                "duration_cut_in": 2.5,
                "y_target": 0.0,
                "t_brake": 2.0 if braking else 999.0,
                "a_brake": float(-3.0 - 0.3 * (i // 2)) if braking else 0.0,
                "mu_road": 1.0,
            })
        return configs

    def train(self, total_timesteps: int = 150_000, rollout_steps: int = 2048,
              batch_size: int = 64, n_epochs: int = 10,
              checkpoint_dir=CHECKPOINT_DIR, eval_interval: int = 2,
              best_filename: str = "best_ppo_model.pt",
              final_filename: str = "final_ppo_model.pt") -> Dict[str, List[float]]:
        """Main PPO training loop. Saves the checkpoint with the best evaluation return."""
        checkpoint_dir = str(checkpoint_dir)
        os.makedirs(checkpoint_dir, exist_ok=True)
        buffer = RolloutBuffer(rollout_steps, obs_dim=6, act_dim=2)

        history = {
            "loss": [], "policy_loss": [], "value_loss": [], "mean_reward": [],
            "eval_update": [], "eval_steps": [], "eval_return": [], "eval_rho_safe": [],
            "eval_rho_nonsafety": [], "eval_rho_progress": [], "eval_rho_comfort": [],
            "eval_ltl_safety_rate": [], "eval_ltl_nonsafety_rate": [],
            "eval_collisions": [], "eval_off_road": [],
        }
        timesteps = 0
        update_idx = 0
        best_eval_return = -np.inf

        self.env.set_disturbance(self._sample_train_disturbance())
        obs, _ = self.env.reset(seed=self.seed)
        episode_rewards: List[float] = []
        curr_ep_reward = 0.0

        print(f"Starting PPO Training for {total_timesteps} total steps...")

        while timesteps < total_timesteps:
            buffer.reset()
            for _ in range(rollout_steps):
                obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    raw_t, log_prob_t, value_t = self.policy(obs_t, deterministic=False)
                    env_action = self.policy.to_env_action(raw_t).squeeze(0).cpu().numpy()
                raw_np = raw_t.squeeze(0).cpu().numpy()
                log_prob_np = log_prob_t.item()
                val_np = value_t.item()

                next_obs, reward, terminated, truncated, _ = self.env.step(env_action)
                done = terminated or truncated
                curr_ep_reward += reward

                train_reward = reward
                if truncated and not terminated:
                    with torch.no_grad():
                        next_t = torch.as_tensor(next_obs, dtype=torch.float32).unsqueeze(0)
                        train_reward += self.gamma * self.policy.get_value(next_t).item()

                buffer.add(obs, raw_np, train_reward, float(done), val_np, log_prob_np)
                timesteps += 1

                if done:
                    episode_rewards.append(curr_ep_reward)
                    curr_ep_reward = 0.0
                    self.env.set_disturbance(self._sample_train_disturbance())
                    obs, _ = self.env.reset()
                else:
                    obs = next_obs

            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                last_val = self.policy.get_value(obs_t).item()
            buffer.compute_gae(last_val, self.gamma, self.gae_lambda)

            obs_b = torch.as_tensor(buffer.obs, dtype=torch.float32)
            act_b = torch.as_tensor(buffer.actions, dtype=torch.float32)
            old_log_probs_b = torch.as_tensor(buffer.log_probs, dtype=torch.float32)
            returns_b = torch.as_tensor(buffer.returns, dtype=torch.float32)
            advantages_b = torch.as_tensor(buffer.advantages, dtype=torch.float32)
            advantages_b = (advantages_b - advantages_b.mean()) / (advantages_b.std() + 1e-8)

            actor_params = self.policy.actor_parameters()
            critic_params = self.policy.critic_parameters()
            losses, pol_losses, val_losses = [], [], []
            for _ in range(n_epochs):
                indices = self.rng.permutation(rollout_steps)
                for start in range(0, rollout_steps, batch_size):
                    batch_idx = indices[start:start + batch_size]

                    new_log_probs, entropy, new_values = self.policy.evaluate_actions(
                        obs_b[batch_idx], act_b[batch_idx]
                    )

                    ratios = torch.exp(new_log_probs - old_log_probs_b[batch_idx])

                    surr1 = ratios * advantages_b[batch_idx]
                    surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages_b[batch_idx]
                    policy_loss = -torch.min(surr1, surr2).mean()

                    value_loss = 0.5 * ((new_values - returns_b[batch_idx]) ** 2).mean()

                    loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy.mean()

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(actor_params, self.max_grad_norm)
                    nn.utils.clip_grad_norm_(critic_params, self.max_grad_norm)
                    self.optimizer.step()

                    losses.append(loss.item())
                    pol_losses.append(policy_loss.item())
                    val_losses.append(value_loss.item())

            update_idx += 1
            mean_loss = float(np.mean(losses))
            mean_rew = float(np.mean(episode_rewards[-10:])) if len(episode_rewards) > 0 else 0.0
            history["loss"].append(mean_loss)
            history["policy_loss"].append(float(np.mean(pol_losses)))
            history["value_loss"].append(float(np.mean(val_losses)))
            history["mean_reward"].append(mean_rew)

            if update_idx % eval_interval == 0 or timesteps >= total_timesteps:
                stats = self.evaluate()
                history["eval_update"].append(update_idx)
                history["eval_steps"].append(timesteps)
                history["eval_return"].append(stats["mean_return"])
                history["eval_rho_safe"].append(stats["mean_rho_safe"])
                history["eval_rho_nonsafety"].append(stats["mean_rho_nonsafety"])
                history["eval_rho_progress"].append(stats["mean_rho_progress"])
                history["eval_rho_comfort"].append(stats["mean_rho_comfort"])
                history["eval_ltl_safety_rate"].append(stats["ltl_safety_rate"])
                history["eval_ltl_nonsafety_rate"].append(stats["ltl_nonsafety_rate"])
                history["eval_collisions"].append(stats["collisions"])
                history["eval_off_road"].append(stats["off_road"])
                print(f"Update {update_idx:3d} | Steps: {timesteps:6d}/{total_timesteps} | "
                      f"Loss: {mean_loss:8.3f} | EpReward: {mean_rew:8.2f} | "
                      f"Eval ret: {stats['mean_return']:7.2f} | rho_safe: {stats['mean_rho_safe']:6.2f} | "
                      f"rho_ns: {stats['mean_rho_nonsafety']:6.2f} | "
                      f"LTL(S/NS): {100*stats['ltl_safety_rate']:4.0f}%/{100*stats['ltl_nonsafety_rate']:4.0f}% | "
                      f"Coll: {stats['collisions']} | Off: {stats['off_road']}")

                if stats["mean_return"] > best_eval_return:
                    best_eval_return = stats["mean_return"]
                    self.save(os.path.join(checkpoint_dir, best_filename))

        self.save(os.path.join(checkpoint_dir, final_filename))
        print(f"PPO Training Complete. Best model saved to: {os.path.join(checkpoint_dir, best_filename)}")
        return history

    def evaluate(self) -> Dict[str, float]:
        """Deterministic rollouts on the fixed evaluation scenarios (own env); measures return, STL safety/non-safety robustness, and LTL satisfaction."""
        env = self.eval_env
        rho_safes, rho_ns, rho_progs, rho_comfs = [], [], [], []
        ltl_s_rates, ltl_ns_rates = [], []
        min_distances, returns = [], []
        collisions = 0
        off_road = 0

        for cfg in self._eval_configs:
            env.set_disturbance(cfg)
            obs, _ = env.reset()
            done = False
            ep_return = 0.0
            collided = went_off_road = False
            while not done:
                action = self.policy.act_numpy(obs, deterministic=True)
                obs, reward, term, trunc, info = env.step(action)
                ep_return += reward
                done = term or trunc
                collided = collided or info["is_collision"]
                went_off_road = went_off_road or info["is_off_road"]

            collisions += int(collided)
            off_road += int(went_off_road)
            traj = env.get_trajectory()
            ev = self.monitor.eval_composite(traj)
            rho_safes.append(ev["rho_safe"])
            rho_ns.append(ev["rho_nonsafety"])
            rho_progs.append(ev["rho_progress"])
            rho_comfs.append(ev["rho_comfort"])
            ltl_s_rates.append(float(ev["ltl_all_safety"]))
            ltl_ns_rates.append(float(ev["ltl_nonsafety_rate"]))
            min_distances.append(float(np.min(traj.get("d_rel"))))
            returns.append(ep_return)

        return {
            "mean_rho_safe": float(np.mean(rho_safes)),
            "mean_rho_nonsafety": float(np.mean(rho_ns)),
            "mean_rho_progress": float(np.mean(rho_progs)),
            "mean_rho_comfort": float(np.mean(rho_comfs)),
            "ltl_safety_rate": float(np.mean(ltl_s_rates)),
            "ltl_nonsafety_rate": float(np.mean(ltl_ns_rates)),
            "min_distance": float(np.min(min_distances)),
            "mean_return": float(np.mean(returns)),
            "collisions": collisions,
            "off_road": off_road,
        }

    def save(self, filepath):
        torch.save({
            "model_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, filepath)

    def load(self, filepath):
        self.policy = load_policy(filepath)
