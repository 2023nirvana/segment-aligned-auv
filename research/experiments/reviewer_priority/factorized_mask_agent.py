"""Factorized event-mask ablations for the ICASSP reviewer study.

The two controlled factors are:

1. whether the task-Q target terminates at target arrival; and
2. whether the Lyapunov target *and* sampled actor/dual drift terminate there.

Keeping the Lyapunov target and drift under one factor avoids the internally
inconsistent ablation in which the critic is segmented but the policy
constraint still crosses the event boundary.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hilac_agent import HiLACAgent
from lac_core import device


class FactorizedMaskHiLAC(HiLACAgent):
    """HiLAC with independently controlled task and Lyapunov horizons."""

    def __init__(
        self,
        *args,
        mask_task_q: bool,
        mask_lyapunov: bool,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.mask_task_q = bool(mask_task_q)
        self.mask_lyapunov = bool(mask_lyapunov)

    def _factor_masks(self, events: torch.Tensor):
        zeros = torch.zeros_like(events)
        q_events = events if self.mask_task_q else zeros
        l_events = events if self.mask_lyapunov else zeros
        active_drift = 1.0 - l_events
        return q_events, l_events, active_drift

    def train(self):
        if len(self.buffer) < self.batch_size:
            return {}
        self.update_count += 1
        batch = self.buffer.sample(self.batch_size)
        if batch is None:
            return {}
        states, actions, rewards, next_states, events, costs, indices, weights = batch
        states = torch.as_tensor(states, dtype=torch.float32, device=device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=device)
        events = torch.as_tensor(events, dtype=torch.float32, device=device).unsqueeze(1)
        costs = torch.as_tensor(costs, dtype=torch.float32, device=device).unsqueeze(1)
        weights_t = torch.as_tensor(weights, dtype=torch.float32, device=device).unsqueeze(1)

        q_events, l_events, active_drift = self._factor_masks(events)
        q_loss, td_errors = self._update_q_critic(
            states, actions, rewards, next_states, q_events, weights_t
        )
        lyap_loss = self._update_lyap_critic(
            states, actions, costs, next_states, l_events
        )
        constraint_info = self._compute_constraint_factorized(
            states, actions, costs, next_states, active_drift
        )
        if self.update_count > self.lambda_warmup:
            self._update_lambda(constraint_info)
        actor_loss = self._update_actor_factorized(states, constraint_info)
        self._update_alpha(states)
        self._soft_update()
        self.buffer.update_priorities(indices, td_errors)
        self._record_metrics(actor_loss, q_loss, lyap_loss, constraint_info)
        return {
            "actor_loss": actor_loss,
            "q_loss": q_loss,
            "lyap_loss": lyap_loss,
            "lambda": self.lambda_value,
            "alpha": self.alpha.item(),
            "constraint_sat": constraint_info["satisfaction_rate"],
            "constraint_mean": constraint_info["mean"],
        }

    def _compute_constraint_factorized(
        self, states, actions, costs, next_states, active_drift
    ):
        with torch.no_grad():
            next_actions, _, _ = self.actor.sample(next_states)
            current = self.lyap_critic(states, actions)
            following = self.lyap_critic(next_states, next_actions)
            raw = following - current + self.alpha3 * costs
            selected = raw[active_drift.squeeze(1) > 0.5]
            if selected.numel() == 0:
                selected = torch.zeros(1, device=device)
            selected_decay = (following - current)[active_drift > 0.5]
            decay_rate = (
                (selected_decay < 0).float().mean().item()
                if selected_decay.numel()
                else 0.0
            )
        return {
            "constraint": raw,
            "mean": selected.mean().item(),
            "satisfaction_rate": (selected <= 0).float().mean().item(),
            "decay_rate": decay_rate,
            "L_current": current.mean().item(),
            "L_next": following.mean().item(),
            "_next_states": next_states,
            "_costs": costs,
            "_active": active_drift,
        }

    def _update_actor_factorized(self, states, info):
        new_actions, log_probs, _ = self.actor.sample(states)
        q1, q2 = self.q_critic(states, new_actions)
        task_loss = -torch.min(q1, q2).mean()
        entropy_loss = (self.alpha * log_probs).mean()
        lyap_loss = torch.zeros((), device=device)
        if self.update_count > self.lambda_warmup // 2:
            current = self.lyap_critic(states, new_actions)
            next_actions, _, _ = self.actor.sample(info["_next_states"])
            following = self.lyap_critic(info["_next_states"], next_actions)
            raw = following - current.detach() + self.alpha3 * info["_costs"]
            active = info["_active"]
            denom = active.sum().clamp_min(1.0)
            lyap_loss = self.lambda_value * (F.relu(raw) * active).sum() / denom
            lyap_loss = lyap_loss + 0.001 * current.mean()
        actor_loss = (
            task_loss
            + entropy_loss
            + lyap_loss
            + 0.01 * new_actions.square().mean()
        )
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        return actor_loss.item()

