import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


class ActorCritic(nn.Module):
    OBS_SCALE = (50.0, 10.0, 22.0, 3.5, 0.5, 3.5)
    ACT_LOW = (-6.0, -0.35)
    ACT_HIGH = (3.5, 0.35)
    ACT_SCALE = (3.5, 0.35)
    INIT_STD = (0.3, 0.1)
    LOG_STD_MIN, LOG_STD_MAX = -3.0, 0.5

    def __init__(self, obs_dim: int = 6, act_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        assert obs_dim == len(self.OBS_SCALE) and act_dim == len(self.ACT_LOW)
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.register_buffer("obs_scale", torch.tensor(self.OBS_SCALE, dtype=torch.float32))
        self.register_buffer("act_low", torch.tensor(self.ACT_LOW, dtype=torch.float32))
        self.register_buffer("act_high", torch.tensor(self.ACT_HIGH, dtype=torch.float32))
        self.register_buffer("act_scale", torch.tensor(self.ACT_SCALE, dtype=torch.float32))

        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim)
        )
        self.log_std = nn.Parameter(torch.log(torch.tensor(self.INIT_STD, dtype=torch.float32)))

        self.critic_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic_net[-1].weight, gain=1.0)

    def actor_parameters(self):
        return list(self.actor_net.parameters()) + [self.log_std]

    def critic_parameters(self):
        return list(self.critic_net.parameters())

    def _normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return obs / self.obs_scale

    def get_distribution(self, obs: torch.Tensor) -> Normal:
        mean = self.actor_net(self._normalize(obs))
        std = torch.exp(self.log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX))
        return Normal(mean, std)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_net(self._normalize(obs)).squeeze(-1)

    def to_env_action(self, raw_action: torch.Tensor) -> torch.Tensor:
        """Map a raw policy sample to the bounded [a, delta] the environment accepts."""
        return torch.clamp(raw_action * self.act_scale, self.act_low, self.act_high)

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        """
        Returns (raw_action, log_prob_of_raw_action, value).
        Pass ``to_env_action(raw_action)`` to the environment; keep ``raw_action`` for PPO.
        """
        dist = self.get_distribution(obs)
        raw_action = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(raw_action).sum(dim=-1)
        value = self.get_value(obs)
        return raw_action, log_prob, value

    def evaluate_actions(self, obs: torch.Tensor, raw_actions: torch.Tensor):
        """Used during PPO update to evaluate log-probabilities of *raw* actions, entropy, and values."""
        dist = self.get_distribution(obs)
        log_prob = dist.log_prob(raw_actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.get_value(obs)
        return log_prob, entropy, value

    def act_numpy(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Environment-ready (bounded) numpy action for a single observation."""
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            dist = self.get_distribution(obs_tensor)
            raw_action = dist.mean if deterministic else dist.sample()
            return self.to_env_action(raw_action).squeeze(0).cpu().numpy()


def load_policy(checkpoint_path) -> ActorCritic:
    """Load an ActorCritic from a checkpoint written by ``PPOTrainer.save`` (eval mode)."""
    policy = ActorCritic()
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    return policy
