import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

def _layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer

class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 15, action_dim: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.backbone = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )
        self.actor_mean = _layer_init(nn.Linear(hidden_dim, action_dim), std=0.01)
        self.actor_log_std = nn.Parameter(torch.zeros(1, action_dim))
        self.critic = _layer_init(nn.Linear(hidden_dim, 1), std=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        features = self.backbone(obs)
        mean = torch.tanh(self.actor_mean(features))
        log_std = torch.clamp(self.actor_log_std, -2.5, 0.5)
        std = torch.exp(log_std).expand_as(mean)
        dist = Normal(mean, std)
        value = self.critic(features).squeeze(-1)
        return dist, value

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, float, float]:
        device = next(self.parameters()).device
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        dist, value = self.forward(obs_t)
        action = dist.mean if deterministic else dist.sample()
        action_clipped = torch.clamp(action, -1.0, 1.0)
        log_prob = dist.log_prob(action_clipped).sum(dim=-1)
        return (
            action_clipped.squeeze(0).cpu().numpy(),
            float(log_prob.item()),
            float(value.item()),
        )

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, values = self.forward(obs)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_probs, entropy, values

class RolloutBuffer:
    def __init__(self, capacity: int, obs_dim: int = 15, action_dim: int = 2):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.log_probs = np.zeros(capacity, dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.values = np.zeros(capacity, dtype=np.float32)
        self.advantages = np.zeros(capacity, dtype=np.float32)
        self.returns = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0

    def add(self, obs: np.ndarray, action: np.ndarray, log_prob: float, reward: float, done: bool, value: float):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = float(done)
        self.values[self.ptr] = value
        self.ptr += 1

    def compute_gae(self, last_value: float, gamma: float = 0.99, gae_lambda: float = 0.95):
        gae = 0.0
        for t in reversed(range(self.ptr)):
            next_non_terminal = 1.0 - self.dones[t]
            next_val = last_value if t == self.ptr - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            self.advantages[t] = gae
        self.returns[: self.ptr] = self.advantages[: self.ptr] + self.values[: self.ptr]

    def reset(self):
        self.ptr = 0

class PPOTrainer:
    def __init__(
        self,
        model: ActorCritic,
        lr: float = 3e-4,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        update_epochs: int = 8,
        batch_size: int = 128,
        max_grad_norm: float = 0.5,
        device: str | None = None,
    ):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)

        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.update_epochs = update_epochs
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        n = buffer.ptr
        obs_t = torch.as_tensor(buffer.obs[:n], dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(buffer.actions[:n], dtype=torch.float32, device=self.device)
        old_log_probs_t = torch.as_tensor(buffer.log_probs[:n], dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(buffer.advantages[:n], dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(buffer.returns[:n], dtype=torch.float32, device=self.device)

        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        total_pg_loss = 0.0
        total_vf_loss = 0.0
        total_entropy = 0.0
        updates = 0

        indices = np.arange(n)
        for _ in range(self.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, n, self.batch_size):
                mb_idx = indices[start : start + self.batch_size]
                new_log_probs, entropy, values = self.model.evaluate_actions(obs_t[mb_idx], act_t[mb_idx])

                ratio = torch.exp(new_log_probs - old_log_probs_t[mb_idx])
                surr1 = ratio * adv_t[mb_idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t[mb_idx]
                pg_loss = -torch.min(surr1, surr2).mean()

                vf_loss = 0.5 * ((values - ret_t[mb_idx]) ** 2).mean()
                ent_loss = entropy.mean()

                loss = pg_loss + self.vf_coef * vf_loss - self.ent_coef * ent_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_pg_loss += float(pg_loss.item())
                total_vf_loss += float(vf_loss.item())
                total_entropy += float(ent_loss.item())
                updates += 1

        buffer.reset()
        return {
            "policy_loss": total_pg_loss / max(1, updates),
            "value_loss": total_vf_loss / max(1, updates),
            "entropy": total_entropy / max(1, updates),
        }
