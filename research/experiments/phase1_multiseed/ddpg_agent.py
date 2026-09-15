"""A genuine DDPG update built on the archived actor/critic network definitions."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from base_agent import device
from td3 import TD3


class DDPGAgent(TD3):
    """Single-Q target, no target-policy smoothing, and one actor update per critic update."""

    def __init__(self, *args, **kwargs):
        kwargs.update({"policy_freq": 1, "policy_noise": 0.0, "noise_clip": 0.0})
        super().__init__(*args, **kwargs)
        self.algorithm_name = "DDPG"

    def train(self):
        if len(self.replay_buffer) < self.batch_size:
            return 0.0, 0.0
        self.total_it += 1
        state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size)
        state = torch.as_tensor(state, dtype=torch.float32, device=device)
        action = torch.as_tensor(action, dtype=torch.float32, device=device)
        reward = torch.as_tensor(reward, dtype=torch.float32, device=device).unsqueeze(1)
        next_state = torch.as_tensor(next_state, dtype=torch.float32, device=device)
        done = torch.as_tensor(done, dtype=torch.float32, device=device).unsqueeze(1)
        with torch.no_grad():
            next_action = self.actor_target(next_state)
            target_q, _ = self.critic_target(next_state, next_action)
            target_q = reward + (1.0 - done) * self.discount * target_q
        current_q, _ = self.critic(state, action)
        critic_loss = F.mse_loss(current_q, target_q)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        actor_loss = -self.critic.Q1(state, self.actor(state)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        self._soft_update()
        self.training_metrics["actor_loss"].append(actor_loss.item())
        self.training_metrics["critic_loss"].append(critic_loss.item())
        return actor_loss.item(), critic_loss.item()

