# td3.py
# ----------------------------------------
# Twin Delayed DDPG (TD3) - Baseline Algorithm
# 继承统一基类，确保与其他算法公平对比
# ----------------------------------------
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from typing import Tuple, Optional
from base_agent import BaseAgent, device


class PolicyNet(nn.Module):
    """Deterministic Policy Network (TD3 style)"""
    def __init__(self, state_dim: int, hidden_dim: int, action_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return torch.tanh(self.fc4(x))


class QValueNet(nn.Module):
    """Twin Q-Network (TD3 style)"""
    def __init__(self, state_dim: int, hidden_dim: int, action_dim: int):
        super().__init__()
        # Q1
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 1)
        # Q2
        self.fc3 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out2 = nn.Linear(hidden_dim, 1)

    def forward(self, x, a):
        cat = torch.cat([x, a], dim=1)
        x1 = F.relu(self.fc1(cat))
        x1 = F.relu(self.fc2(x1))
        Q1 = self.fc_out(x1)
        x2 = F.relu(self.fc3(cat))
        x2 = F.relu(self.fc4(x2))
        Q2 = self.fc_out2(x2)
        return Q1, Q2

    def Q1(self, x, a):
        cat = torch.cat([x, a], dim=1)
        x = F.relu(self.fc1(cat))
        x = F.relu(self.fc2(x))
        return self.fc_out(x)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)


class TD3(BaseAgent):
    """
    Twin Delayed DDPG (TD3) - 经典基线算法
    
    继承BaseAgent，使用统一的稳定性评估方法
    确保与Lyapunov-SAC等算法的公平对比
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        discount: float = 0.99,
        tau: float = 0.005,
        lr: float = 3e-4,
        batch_size: int = 256,
        policy_freq: int = 2,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        buffer_size: int = 100000,
    ):
        super().__init__(state_dim, action_dim)
        
        self.algorithm_name = "TD3"
        self.hidden_dim = hidden_dim
        self.discount = discount
        self.tau = tau
        self.batch_size = batch_size
        self.policy_freq = policy_freq
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        
        # Actor
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        
        # Critic
        self.critic = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        
        # Replay Buffer
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # 指标跟踪
        self.training_metrics = {
            'actor_loss': [],
            'critic_loss': [],
        }
    
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(device)
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy().flatten()
        return action
    
    def store_transition(self, state: np.ndarray, action: np.ndarray,
                        reward: float, next_state: np.ndarray, done: bool = False):
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train(self) -> Tuple[float, float]:
        """
        执行一步训练
        
        Returns:
            (actor_loss, critic_loss)
        """
        if len(self.replay_buffer) < self.batch_size:
            return 0.0, 0.0
        
        self.total_it += 1
        
        # Sample batch
        state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size)
        
        state = torch.FloatTensor(state).to(device)
        action = torch.FloatTensor(action).to(device)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(device)
        next_state = torch.FloatTensor(next_state).to(device)
        done = torch.FloatTensor(done).unsqueeze(1).to(device)
        
        # Compute target Q
        with torch.no_grad():
            # Target policy smoothing
            noise = (torch.randn_like(action) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_action = (self.actor_target(next_state) + noise).clamp(-1, 1)
            
            # Clipped double Q
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + (1 - done) * self.discount * target_Q
        
        # Update Critic
        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        
        # Delayed policy update
        actor_loss = 0.0
        if self.total_it % self.policy_freq == 0:
            actor_loss = -self.critic.Q1(state, self.actor(state)).mean()
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()
            
            # Soft update target networks
            self._soft_update()
            
            actor_loss = actor_loss.item()
        
        # Record metrics
        if actor_loss != 0:
            self.training_metrics['actor_loss'].append(actor_loss)
        self.training_metrics['critic_loss'].append(critic_loss.item())
        
        return actor_loss, critic_loss.item()
    
    def _soft_update(self):
        """Soft update target networks"""
        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    # ==================== 公开接口 ====================
    
    def get_algorithm_specific_metrics(self) -> dict:
        """获取TD3特有指标"""
        return {
            'policy_freq': self.policy_freq,
            'policy_noise': self.policy_noise,
        }
    
    def get_stability_metrics(self) -> Tuple[float, float, float]:
        """
        获取稳定性指标 (为了与Lyapunov-SAC接口一致)
        
        TD3没有Lyapunov约束，返回通用稳定性指标
        """
        stability = self.get_stability()
        return stability, 0.0, stability  # (avg, violation_rate, satisfaction_rate)
    
    # ==================== 保存/加载 ====================
    
    def save(self, path: str, episode: int, idx: int):
        """保存模型"""
        ep_str = "_" + str(episode)
        idx_str = "_" + str(idx)
        prefix = path + "TD3" + idx_str + ep_str
        
        torch.save(self.actor.state_dict(), prefix + "_actor.pth")
        torch.save(self.critic.state_dict(), prefix + "_critic.pth")
        torch.save(self.actor_target.state_dict(), prefix + "_actor_target.pth")
        torch.save(self.critic_target.state_dict(), prefix + "_critic_target.pth")
        torch.save(self.actor_optimizer.state_dict(), prefix + "_actor_optimizer.pth")
        torch.save(self.critic_optimizer.state_dict(), prefix + "_critic_optimizer.pth")
    
    def load(self, path: str, episode: int, idx: int):
        """加载模型"""
        ep_str = "_" + str(episode)
        idx_str = "_" + str(idx)
        prefix = path + "TD3" + idx_str + ep_str
        
        self.actor.load_state_dict(
            torch.load(prefix + "_actor.pth", map_location=device, weights_only=False)
        )
        self.critic.load_state_dict(
            torch.load(prefix + "_critic.pth", map_location=device, weights_only=False)
        )
        
        # 重建目标网络
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        
        # 尝试加载优化器 (可选)
        try:
            self.actor_optimizer.load_state_dict(
                torch.load(prefix + "_actor_optimizer.pth", map_location=device, weights_only=False)
            )
            self.critic_optimizer.load_state_dict(
                torch.load(prefix + "_critic_optimizer.pth", map_location=device, weights_only=False)
            )
        except FileNotFoundError:
            pass  # 优化器文件不存在时跳过
