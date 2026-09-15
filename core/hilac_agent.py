# hilac_agent.py
# ===============================================
# HiLAC Agent: Hierarchical Lyapunov Actor-Critic
# Phase 1 主算法实现
# ===============================================

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from collections import deque

from lac_core import (
    LyapunovCriticV2, TwinQCritic, GaussianPolicyV2,
    PrioritizedReplayBuffer, SubtaskManager, device
)


class HiLACAgent:
    """
    HiLAC: Hierarchical Lyapunov Actor-Critic
    
    核心创新:
    1. 子任务分解的Lyapunov框架
    2. 正确的二次型代价函数
    3. 保守的约束参数 (α₃ = 0.02-0.05)
    4. 双时间尺度更新
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        # 学习率
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        lr_lyap: float = 1e-4,  # Lyapunov慢更新
        # 折扣和软更新
        gamma: float = 0.99,
        tau: float = 0.005,
        # Lyapunov参数 - 关键!
        alpha3: float = 0.03,  # 保守值
        lambda_init: float = 0.01,
        lambda_lr: float = 5e-5,
        lambda_max: float = 0.5,  # 上限更保守
        lambda_warmup: int = 10000,
        # SAC熵参数
        alpha_init: float = 0.2,
        alpha_lr: float = 3e-4,
        target_entropy: float = None,
        # 其他
        batch_size: int = 256,
        buffer_size: int = 200000,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        
        # Lyapunov参数
        self.alpha3 = alpha3
        self.lambda_value = lambda_init
        self.lambda_lr = lambda_lr
        self.lambda_max = lambda_max
        self.lambda_warmup = lambda_warmup
        
        # ========== 网络初始化 ==========
        # Actor
        self.actor = GaussianPolicyV2(state_dim, action_dim, hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        
        # Q-Critic (任务奖励)
        self.q_critic = TwinQCritic(state_dim, action_dim, hidden_dim).to(device)
        self.q_critic_target = copy.deepcopy(self.q_critic)
        self.q_optimizer = torch.optim.Adam(self.q_critic.parameters(), lr=lr_critic)
        
        # Lyapunov Critic (稳定性)
        self.lyap_critic = LyapunovCriticV2(state_dim, action_dim, hidden_dim).to(device)
        self.lyap_target = copy.deepcopy(self.lyap_critic)
        self.lyap_optimizer = torch.optim.Adam(self.lyap_critic.parameters(), lr=lr_lyap)
        
        # 熵系数
        self.target_entropy = target_entropy if target_entropy else -action_dim
        self.log_alpha = torch.tensor(np.log(alpha_init), requires_grad=True, device=device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
        
        # 经验回放
        self.buffer = PrioritizedReplayBuffer(buffer_size)
        
        # 子任务管理
        self.subtask_mgr = SubtaskManager()
        
        # 训练计数
        self.total_steps = 0
        self.update_count = 0
        
        # 指标追踪
        self.metrics = {
            'actor_loss': deque(maxlen=100),
            'q_loss': deque(maxlen=100),
            'lyap_loss': deque(maxlen=100),
            'constraint_mean': deque(maxlen=100),
            'constraint_satisfaction': deque(maxlen=100),
            'lambda': deque(maxlen=100),
            'alpha': deque(maxlen=100),
        }
        
    @property
    def alpha(self):
        return self.log_alpha.exp()
    
    # ========== 动作选择 ==========
    
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """选择动作"""
        state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            action = self.actor.get_action(state_t, deterministic)
        return action.cpu().numpy().flatten()
    
    # ========== 经验存储 ==========
    
    def store_transition(self, state, action, reward, next_state, done, 
                        dist_to_target=0, dist_to_neighbors=100, velocity=None):
        """存储转移并计算cost"""
        if velocity is None:
            velocity = np.zeros(2)
        
        # 计算子任务cost
        subtask = self.subtask_mgr.get_subtask(dist_to_target, False)
        cost = self.subtask_mgr.compute_subtask_cost(
            state, action, subtask, 
            dist_to_target, dist_to_neighbors, velocity
        )
        
        self.buffer.push(state, action, reward, next_state, done, cost)
        self.total_steps += 1
    
    # ========== 训练 ==========
    
    def train(self) -> Dict:
        """执行一步训练"""
        if len(self.buffer) < self.batch_size:
            return {}
        
        self.update_count += 1
        
        # 采样
        batch = self.buffer.sample(self.batch_size)
        if batch is None:
            return {}
        
        states, actions, rewards, next_states, dones, costs, indices, weights = batch
        
        # 转tensor
        states = torch.FloatTensor(states).to(device)
        actions = torch.FloatTensor(actions).to(device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
        next_states = torch.FloatTensor(next_states).to(device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(device)
        costs = torch.FloatTensor(costs).unsqueeze(1).to(device)
        weights_t = torch.FloatTensor(weights).unsqueeze(1).to(device)
        
        # 1. 更新Q-Critic
        q_loss, td_errors = self._update_q_critic(
            states, actions, rewards, next_states, dones, weights_t
        )
        
        # 2. 更新Lyapunov Critic
        lyap_loss = self._update_lyap_critic(
            states, actions, costs, next_states, dones
        )
        
        # 3. 计算Lyapunov约束
        constraint_info = self._compute_constraint(
            states, actions, costs, next_states
        )
        
        # 4. 更新Lambda (warmup后)
        if self.update_count > self.lambda_warmup:
            self._update_lambda(constraint_info)
        
        # 5. 更新Actor
        actor_loss = self._update_actor(states, constraint_info)
        
        # 6. 更新Alpha
        self._update_alpha(states)
        
        # 7. 软更新目标网络
        self._soft_update()
        
        # 8. 更新优先级
        self.buffer.update_priorities(indices, td_errors)
        
        # 记录指标
        self._record_metrics(actor_loss, q_loss, lyap_loss, constraint_info)
        
        return {
            'actor_loss': actor_loss,
            'q_loss': q_loss,
            'lyap_loss': lyap_loss,
            'lambda': self.lambda_value,
            'alpha': self.alpha.item(),
            'constraint_sat': constraint_info['satisfaction_rate'],
        }
    
    def _update_q_critic(self, states, actions, rewards, next_states, dones, weights):
        """更新Q网络"""
        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_states)
            q1_next, q2_next = self.q_critic_target(next_states, next_actions)
            q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_probs
            q_target = rewards + (1 - dones) * self.gamma * q_next
        
        q1, q2 = self.q_critic(states, actions)
        
        td_error1 = q1 - q_target
        td_error2 = q2 - q_target
        
        q_loss = (weights * (td_error1**2 + td_error2**2)).mean()
        
        self.q_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_critic.parameters(), 1.0)
        self.q_optimizer.step()
        
        td_errors = (td_error1.abs() + td_error2.abs()).detach().cpu().numpy().flatten() / 2
        return q_loss.item(), td_errors
    
    def _update_lyap_critic(self, states, actions, costs, next_states, dones):
        """更新Lyapunov Critic"""
        with torch.no_grad():
            next_actions, _, _ = self.actor.sample(next_states)
            L_target_next = self.lyap_target(next_states, next_actions)
            # Lyapunov Bellman: L(s,a) = c(s,a) + γ·L(s',a')
            L_target = costs + self.gamma * L_target_next * (1 - dones)
            L_target = torch.clamp(L_target, 0, 50)  # 防止爆炸
        
        L_current = self.lyap_critic(states, actions)
        lyap_loss = F.smooth_l1_loss(L_current, L_target)
        
        self.lyap_optimizer.zero_grad()
        lyap_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.lyap_critic.parameters(), 0.5)
        self.lyap_optimizer.step()
        
        return lyap_loss.item()
    
    def _compute_constraint(self, states, actions, costs, next_states):
        """计算Lyapunov约束"""
        with torch.no_grad():
            next_actions, _, _ = self.actor.sample(next_states)
            L_current = self.lyap_critic(states, actions)
            L_next = self.lyap_critic(next_states, next_actions)
            
            # 约束: L(s',a') - L(s,a) + α₃·c(s,a) ≤ 0
            constraint = L_next - L_current + self.alpha3 * costs
            
            satisfied = (constraint <= 0).float()
            decay_rate = (L_current > L_next).float().mean().item()
        
        return {
            'constraint': constraint,
            'mean': constraint.mean().item(),
            'satisfaction_rate': satisfied.mean().item(),
            'decay_rate': decay_rate,
            'L_current': L_current.mean().item(),
            'L_next': L_next.mean().item(),
            '_next_states': next_states,
            '_costs': costs,
        }
    
    def _update_lambda(self, info):
        """更新Lagrange乘子"""
        # 使用EMA平滑
        constraint_mean = info['mean']
        self.lambda_value += self.lambda_lr * constraint_mean
        self.lambda_value = np.clip(self.lambda_value, 0, self.lambda_max)
    
    def _update_actor(self, states, constraint_info):
        """更新Actor网络"""
        new_actions, log_probs, _ = self.actor.sample(states)
        
        # 任务损失: 最大化Q
        q1, q2 = self.q_critic(states, new_actions)
        q_min = torch.min(q1, q2)
        task_loss = -q_min.mean()
        
        # 熵损失
        entropy_loss = (self.alpha * log_probs).mean()
        
        # Lyapunov约束损失
        lyap_loss = torch.tensor(0.0, device=device)
        if self.update_count > self.lambda_warmup // 2:
            L_new = self.lyap_critic(states, new_actions)
            
            # 对新动作计算约束
            next_states = constraint_info['_next_states']
            costs = constraint_info['_costs']
            
            next_actions_new, _, _ = self.actor.sample(next_states)
            L_next_new = self.lyap_critic(next_states, next_actions_new)
            
            # 可微分约束
            diff_constraint = L_next_new - L_new.detach() + self.alpha3 * costs
            lyap_loss = self.lambda_value * F.relu(diff_constraint).mean()
            lyap_loss += 0.001 * L_new.mean()  # L正则化
        
        # 动作正则化
        action_reg = 0.01 * (new_actions ** 2).mean()
        
        # 总损失
        actor_loss = task_loss + entropy_loss + lyap_loss + action_reg
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        return actor_loss.item()
    
    def _update_alpha(self, states):
        """更新熵系数"""
        with torch.no_grad():
            _, log_probs, _ = self.actor.sample(states)
        
        alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
        
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
    
    def _soft_update(self):
        """软更新目标网络"""
        for p, tp in zip(self.q_critic.parameters(), self.q_critic_target.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        for p, tp in zip(self.lyap_critic.parameters(), self.lyap_target.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
    
    def _record_metrics(self, actor_loss, q_loss, lyap_loss, info):
        """记录训练指标"""
        self.metrics['actor_loss'].append(actor_loss)
        self.metrics['q_loss'].append(q_loss)
        self.metrics['lyap_loss'].append(lyap_loss)
        self.metrics['constraint_mean'].append(info['mean'])
        self.metrics['constraint_satisfaction'].append(info['satisfaction_rate'])
        self.metrics['lambda'].append(self.lambda_value)
        self.metrics['alpha'].append(self.alpha.item())
    
    def get_metrics_summary(self) -> Dict:
        """获取指标摘要"""
        return {
            key: np.mean(list(val)) if len(val) > 0 else 0.0
            for key, val in self.metrics.items()
        }
    
    # ========== 保存/加载 ==========
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'actor': self.actor.state_dict(),
            'q_critic': self.q_critic.state_dict(),
            'lyap_critic': self.lyap_critic.state_dict(),
            'log_alpha': self.log_alpha.item(),
            'lambda_value': self.lambda_value,
            'update_count': self.update_count,
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        ckpt = torch.load(path, map_location=device, weights_only=False)
        self.actor.load_state_dict(ckpt['actor'])
        self.q_critic.load_state_dict(ckpt['q_critic'])
        self.lyap_critic.load_state_dict(ckpt['lyap_critic'])
        self.q_critic_target = copy.deepcopy(self.q_critic)
        self.lyap_target = copy.deepcopy(self.lyap_critic)
        self.log_alpha = torch.tensor(ckpt['log_alpha'], requires_grad=True, device=device)
        self.lambda_value = ckpt['lambda_value']
        self.update_count = ckpt['update_count']
    
    # ========== 别名方法，兼容不同训练脚本 ==========
    
    def update(self) -> Dict:
        """train()的别名，兼容train_hilac_unified.py"""
        return self.train()
    
    @property
    def log_lambda(self):
        """返回log(lambda)作为tensor, 兼容train_hilac_unified.py"""
        return torch.tensor(np.log(self.lambda_value + 1e-8), device=device)
