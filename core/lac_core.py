# lac_core.py
# ===============================================
# HiLAC: Hierarchical Lyapunov Actor-Critic
# Phase 1 核心算法 - 重新设计版
# ===============================================
# 关键改进:
# 1. 子任务分解: 将巡游分解为(到达→采集→切换)子任务序列
# 2. 正确的Cost函数: 二次型代价满足Lyapunov理论
# 3. 保守的α₃: 从0.2降至0.02-0.05
# 4. 双时间尺度: Lyapunov慢更新, Policy快更新
# ===============================================

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from collections import deque

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============ 网络定义 ============

class LyapunovCriticV2(nn.Module):
    """
    改进的Lyapunov Critic网络
    L(s,a) = ||f_φ(s,a)||² 确保正定
    增加残差连接和更稳定的初始化
    """
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        input_dim = state_dim + action_dim
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim // 2)
        
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        
        # 小增益初始化 - 关键！
        self._init_weights()
        
    def _init_weights(self):
        for m in [self.fc1, self.fc2, self.fc3]:
            nn.init.orthogonal_(m.weight, gain=0.3)
            nn.init.zeros_(m.bias)
    
    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        x = F.elu(self.ln1(self.fc1(x)))
        x = F.elu(self.ln2(self.fc2(x)))
        f_phi = self.fc3(x)
        # L = ||f||² 保证正定
        L = torch.sum(f_phi ** 2, dim=-1, keepdim=True)
        return L


class TwinQCritic(nn.Module):
    """Twin Q网络用于任务奖励"""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        input_dim = state_dim + action_dim
        
        # Q1
        self.q1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        # Q2
        self.q2 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.q1(x), self.q2(x)
    
    def Q1(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.q1(x)


class GaussianPolicyV2(nn.Module):
    """改进的高斯策略网络"""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)
        
        self.LOG_STD_MIN = -20
        self.LOG_STD_MAX = 2
        
    def forward(self, state):
        x = self.shared(state)
        mean = self.mean_head(x)
        log_std = self.log_std_head(x)
        log_std = torch.clamp(log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std
    
    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        
        # 重参数化采样
        noise = torch.randn_like(mean)
        action_raw = mean + std * noise
        action = torch.tanh(action_raw)
        
        # 计算log概率
        log_prob = -0.5 * (((action_raw - mean) / (std + 1e-8))**2 + 
                          2 * log_std + np.log(2 * np.pi))
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        # tanh变换的雅可比修正
        log_prob -= torch.log(1 - action**2 + 1e-6).sum(dim=-1, keepdim=True)
        
        return action, log_prob, mean
    
    def get_action(self, state, deterministic=False):
        mean, log_std = self.forward(state)
        if deterministic:
            return torch.tanh(mean)
        std = log_std.exp()
        return torch.tanh(mean + std * torch.randn_like(mean))


# ============ 经验回放 ============

class PrioritizedReplayBuffer:
    """优先经验回放"""
    def __init__(self, capacity: int, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.max_priority = 1.0
        
    def push(self, state, action, reward, next_state, done, cost=0.0):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        
        self.buffer[self.position] = (state, action, reward, next_state, done, cost)
        self.priorities[self.position] = self.max_priority
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size, beta=0.4):
        if len(self.buffer) < batch_size:
            return None
        
        # 计算采样概率
        priorities = self.priorities[:len(self.buffer)]
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        # 采样
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        
        # 计算重要性权重
        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights /= weights.max()
        
        batch = [self.buffer[i] for i in indices]
        state, action, reward, next_state, done, cost = zip(*batch)
        
        return (
            np.array(state),
            np.array(action),
            np.array(reward),
            np.array(next_state),
            np.array(done),
            np.array(cost),
            indices,
            weights
        )
    
    def update_priorities(self, indices, td_errors):
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = abs(td_error) + 1e-6
            self.max_priority = max(self.max_priority, self.priorities[idx])
    
    def __len__(self):
        return len(self.buffer)


# ============ 子任务管理 ============

class SubtaskManager:
    """
    子任务管理器 - HiLAC的核心
    将巡游任务分解为: 到达(Reach) → 采集(Collect) → 切换(Switch)
    """
    
    # 子任务类型
    REACH = 0    # 到达目标SN附近
    COLLECT = 1  # 悬停采集数据
    SWITCH = 2   # 切换到下一目标
    
    def __init__(self, reach_threshold: float = 15.0):
        self.reach_threshold = reach_threshold
        self.current_subtask = self.REACH
        self.subtask_step = 0
        self.max_collect_steps = 10
        
    def get_subtask(self, dist_to_target: float, is_collecting: bool) -> int:
        """根据状态判断当前子任务"""
        if dist_to_target > self.reach_threshold:
            return self.REACH
        elif is_collecting:
            return self.COLLECT
        else:
            return self.SWITCH
    
    def compute_subtask_cost(self, state, action, subtask: int,
                             dist_to_target: float, 
                             dist_to_neighbors: float,
                             velocity: np.ndarray) -> float:
        """
        计算子任务的Lyapunov代价函数 - 核心设计
        
        Cost必须满足:
        1. 正定: c(s,a) >= 0, 仅在目标状态=0
        2. 可下降: 沿最优轨迹单调减少
        """
        if subtask == self.REACH:
            # 到达子任务: 二次型距离代价
            # c = ||q - q_target||² + w_v||v||²
            pos_cost = (dist_to_target / 100.0) ** 2  # 归一化
            vel_cost = 0.1 * np.linalg.norm(velocity) ** 2
            cost = pos_cost + vel_cost
            
        elif subtask == self.COLLECT:
            # 采集子任务: 保持位置稳定
            # c = ||v||² (速度应趋近0)
            cost = np.linalg.norm(velocity) ** 2
            
        else:  # SWITCH
            # 切换子任务: 最小化到新目标的距离
            cost = (dist_to_target / 100.0) ** 2
        
        # 安全代价: AUV间距过近
        safe_dist = 12.0
        if dist_to_neighbors < safe_dist:
            collision_cost = ((safe_dist - dist_to_neighbors) / safe_dist) ** 2
            cost += 5.0 * collision_cost
        
        return float(cost)
    
    def reset(self):
        self.current_subtask = self.REACH
        self.subtask_step = 0
