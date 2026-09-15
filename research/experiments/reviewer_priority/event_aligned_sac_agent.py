"""Boundary-matched SAC control for the ICASSP SA-LAC study.

This agent shares SA-LAC's Gaussian actor, twin task critics, entropy update,
action regularizer, prioritized replay, dimensions, and event-terminal task
target.  It deliberately has no Lyapunov critic, multiplier, Lyapunov
regularizer, or sampled-drift update.
"""

from __future__ import annotations

import copy
from collections import deque

import numpy as np
import torch

from lac_core import GaussianPolicyV2, PrioritizedReplayBuffer, TwinQCritic, device


class EventAlignedSAC:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha_init: float = 0.2,
        alpha_lr: float = 3e-4,
        target_entropy: float | None = None,
        batch_size: int = 256,
        buffer_size: int = 100000,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.total_steps = 0
        self.update_count = 0
        self.lambda_value = 0.0  # logging compatibility; no multiplier exists

        self.actor = GaussianPolicyV2(state_dim, action_dim, hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.q_critic = TwinQCritic(state_dim, action_dim, hidden_dim).to(device)
        self.q_critic_target = copy.deepcopy(self.q_critic)
        self.q_optimizer = torch.optim.Adam(self.q_critic.parameters(), lr=lr_critic)
        self.target_entropy = target_entropy if target_entropy is not None else -action_dim
        self.log_alpha = torch.tensor(
            np.log(alpha_init), dtype=torch.float32, requires_grad=True, device=device
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
        self.buffer = PrioritizedReplayBuffer(buffer_size)
        self.metrics = {
            "actor_loss": deque(maxlen=100),
            "q_loss": deque(maxlen=100),
            "alpha": deque(maxlen=100),
        }

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor.get_action(state_t, deterministic)
        return action.cpu().numpy().flatten()

    def store_transition(self, state, action, reward, next_state, event, *_, **__):
        self.buffer.push(state, action, reward, next_state, event, 0.0)
        self.total_steps += 1

    def train(self) -> dict:
        if len(self.buffer) < self.batch_size:
            return {}
        batch = self.buffer.sample(self.batch_size)
        if batch is None:
            return {}
        self.update_count += 1
        states, actions, rewards, next_states, events, _, indices, weights = batch
        states = torch.as_tensor(states, dtype=torch.float32, device=device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=device)
        events = torch.as_tensor(events, dtype=torch.float32, device=device).unsqueeze(1)
        weights = torch.as_tensor(weights, dtype=torch.float32, device=device).unsqueeze(1)

        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_states)
            q1_next, q2_next = self.q_critic_target(next_states, next_actions)
            q_next = torch.minimum(q1_next, q2_next) - self.alpha * next_log_probs
            q_target = rewards + self.gamma * (1.0 - events) * q_next
        q1, q2 = self.q_critic(states, actions)
        td1, td2 = q1 - q_target, q2 - q_target
        q_loss = (weights * (td1.square() + td2.square())).mean()
        self.q_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_critic.parameters(), 1.0)
        self.q_optimizer.step()

        new_actions, log_probs, _ = self.actor.sample(states)
        aq1, aq2 = self.q_critic(states, new_actions)
        actor_loss = (
            -torch.minimum(aq1, aq2).mean()
            + (self.alpha * log_probs).mean()
            + 0.01 * new_actions.square().mean()
        )
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        with torch.no_grad():
            _, alpha_log_probs, _ = self.actor.sample(states)
        alpha_loss = -(
            self.log_alpha * (alpha_log_probs + self.target_entropy).detach()
        ).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        for parameter, target in zip(
            self.q_critic.parameters(), self.q_critic_target.parameters()
        ):
            target.data.copy_(self.tau * parameter.data + (1.0 - self.tau) * target.data)
        priorities = ((td1.abs() + td2.abs()) / 2.0).detach().cpu().numpy().ravel()
        self.buffer.update_priorities(indices, priorities)
        self.metrics["actor_loss"].append(float(actor_loss.item()))
        self.metrics["q_loss"].append(float(q_loss.item()))
        self.metrics["alpha"].append(float(self.alpha.item()))
        return {
            "actor_loss": float(actor_loss.item()),
            "q_loss": float(q_loss.item()),
            "alpha": float(self.alpha.item()),
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "method": "Event-aligned SAC",
                "actor": self.actor.state_dict(),
                "q_critic": self.q_critic.state_dict(),
                "log_alpha": float(self.log_alpha.item()),
                "update_count": self.update_count,
                "total_steps": self.total_steps,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"])
        self.q_critic.load_state_dict(checkpoint["q_critic"])
        self.q_critic_target = copy.deepcopy(self.q_critic)
        self.log_alpha = torch.tensor(
            checkpoint["log_alpha"], dtype=torch.float32, requires_grad=True, device=device
        )
        self.update_count = int(checkpoint.get("update_count", 0))
        self.total_steps = int(checkpoint.get("total_steps", 0))
