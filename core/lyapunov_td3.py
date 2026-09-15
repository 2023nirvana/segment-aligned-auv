# lyapunov_sac.py (原 lyapunov_td3.py)
# ----------------------------------------
# Lyapunov-SAC: Lyapunov-based Soft Actor-Critic
# 
# 核心设计原则:
# 1. 稳定性增强不牺牲任务性能
# 2. 使用双Critic架构: Lyapunov Critic (稳定性) + Q Critic (任务奖励)
# 3. Lagrange乘数法处理稳定性约束
# 4. 继承统一基类，确保公平对比
# 5. Phase 2: 整合EALF (环境感知Lyapunov函数)
# 6. Phase 2: 整合BLF (屏障Lyapunov函数) 约束
# ----------------------------------------
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from typing import Tuple, Dict, Optional
from base_agent import BaseAgent, device

# Phase 2 modules
try:
    from ealf_module import EALFManager, AdaptiveAlpha3
    EALF_AVAILABLE = True
except ImportError:
    EALF_AVAILABLE = False
    print("Warning: EALF module not available, Phase 2 features disabled")


class LyapunovCritic(nn.Module):
    """Lyapunov Critic: L(s,a) = ||f_φ(s,a)||² 确保正定"""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self._init_weights()
    
    def _init_weights(self):
        for m in [self.fc1, self.fc2, self.fc3]:
            nn.init.orthogonal_(m.weight, gain=0.5)
            nn.init.zeros_(m.bias)
    
    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        f_phi = self.fc3(x)
        return torch.sum(f_phi ** 2, dim=1, keepdim=True)


class TwinQNetwork(nn.Module):
    """Twin Q-Network for task reward"""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.q1_fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.q1_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q1_out = nn.Linear(hidden_dim, 1)
        self.q2_fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.q2_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q2_out = nn.Linear(hidden_dim, 1)
    
    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        q1 = F.relu(self.q1_fc1(x))
        q1 = F.relu(self.q1_fc2(q1))
        q1 = self.q1_out(q1)
        q2 = F.relu(self.q2_fc1(x))
        q2 = F.relu(self.q2_fc2(q2))
        q2 = self.q2_out(q2)
        return q1, q2
    
    def Q1(self, state, action):
        x = torch.cat([state, action], dim=1)
        q1 = F.relu(self.q1_fc1(x))
        q1 = F.relu(self.q1_fc2(q1))
        return self.q1_out(q1)


class GaussianPolicy(nn.Module):
    """Gaussian Policy Network (SAC style)"""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.ln3 = nn.LayerNorm(hidden_dim)
        self.LOG_STD_MIN, self.LOG_STD_MAX = -20, 2
    
    def forward(self, state):
        x = F.relu(self.ln1(self.fc1(state)))
        x = F.relu(self.ln2(self.fc2(x)))
        x = F.relu(self.ln3(self.fc3(x)))
        mean = self.mean(x)
        log_std = torch.clamp(self.log_std(x), self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std
    
    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        noise = torch.randn_like(mean)
        action_raw = mean + std * noise
        action = torch.tanh(action_raw)
        log_prob = -0.5 * (((action_raw - mean) / (std + 1e-8)) ** 2 + 
                          2 * log_std + np.log(2 * np.pi))
        log_prob = log_prob.sum(dim=1, keepdim=True)
        log_prob -= torch.log(1 - action ** 2 + 1e-6).sum(dim=1, keepdim=True)
        return action, log_prob, mean
    
    def get_action(self, state, deterministic=False):
        mean, log_std = self.forward(state)
        if deterministic:
            return torch.tanh(mean)
        std = log_std.exp()
        return torch.tanh(mean + std * torch.randn_like(mean))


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


class LyapunovSAC(BaseAgent):
    """
    Lyapunov-SAC: 稳定性增强的SAC算法
    
    核心: 双Critic架构
    - Q Critic: 优化任务奖励 (不受稳定性约束影响)
    - Lyapunov Critic: 保证稳定性 (作为软约束)
    
    Actor Loss = -Q(s,a) + λ * Lyap_Constraint + α * log_prob
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        discount: float = 0.99,
        tau: float = 0.005,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        batch_size: int = 256,
        buffer_size: int = 100000,
        alpha3: float = 0.2,
        lambda_init: float = 0.1,
        lambda_lr: float = 1e-4,
        lambda_max: float = 5.0,
        lambda_min: float = 0.0,
        lambda_warmup_steps: int = 5000,
        target_entropy: float = None,
        alpha_init: float = 0.2,
        alpha_lr: float = 1e-4,
        alpha_max: float = None,
        auto_alpha: bool = True,
        use_lyapunov: bool = True,
        use_pbrs: bool = False,
        lyapunov_weight: float = 1.0,
        # 兼容旧参数
        lr_lagrange: float = None,
        beta_init: float = None,
        beta_lr: float = None,
        beta_max: float = None,
        beta_min: float = None,
        cost_scale: float = None,
        use_adaptive_alpha3: bool = None,
        use_reward_critic: bool = None,
        reward_weight: float = None,
        determinism_reg: float = None,
    ):
        super().__init__(state_dim, action_dim)
        
        self.algorithm_name = "Lyapunov-SAC"
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        self.discount = discount
        self.tau = tau
        self.batch_size = batch_size
        self.use_lyapunov = use_lyapunov
        self.use_pbrs = use_pbrs  # PBRS模式：Lyapunov作为奖励整形势函数，不约束actor
        self.lyapunov_weight = lyapunov_weight  # CBF+PPC模式下降低此值
        
        # Policy Network
        self.actor = GaussianPolicy(state_dim, action_dim, hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        
        # Q Networks (任务奖励)
        self.q_critic = TwinQNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.q_critic_target = copy.deepcopy(self.q_critic)
        self.q_critic_optimizer = torch.optim.Adam(self.q_critic.parameters(), lr=lr_critic)
        
        # Lyapunov Critic (稳定性)
        self.lyapunov_critic = LyapunovCritic(state_dim, action_dim, hidden_dim).to(device)
        self.lyapunov_target = copy.deepcopy(self.lyapunov_critic)
        self.lyapunov_optimizer = torch.optim.Adam(self.lyapunov_critic.parameters(), lr=lr_critic)
        
        # Replay Buffer
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # Lyapunov参数
        self.alpha3_base = alpha3
        self.alpha3 = alpha3
        self.lambda_value = lambda_init
        self.lambda_lr = lambda_lr
        self.lambda_max = min(lambda_max, 0.5)  # 保守上限：约束只做温和引导
        self.lambda_min = lambda_min
        self.lambda_warmup_steps = lambda_warmup_steps  # lambda warmup，等Lyapunov Critic稳定
        
        # 自适应alpha3参数（Phase 2: 湍流感知，Phase 1 关闭）
        self.use_adaptive_alpha3 = use_adaptive_alpha3 if use_adaptive_alpha3 is not None else True
        self.turb_estimate = 0.0
        self.turb_ema_beta = 0.9
        self.alpha3_kappa = 0.5
        
        # SAC熵参数
        self.target_entropy = target_entropy if target_entropy else -action_dim
        self.auto_alpha = auto_alpha
        self.alpha_max = alpha_max  # 防止熵系数爆炸
        if auto_alpha:
            self.log_alpha = torch.tensor(np.log(alpha_init), requires_grad=True, device=device)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
        else:
            self.log_alpha = torch.tensor(np.log(alpha_init), device=device)
        
        # 指标跟踪
        self.training_metrics = {
            'actor_loss': [], 'q_loss': [], 'lyapunov_loss': [],
            'lyapunov_constraint': [], 'lambda_value': [],
            'alpha_value': [], 'entropy': [], 'constraint_satisfaction_rate': [],
            'ealf_env_potential': [], 'blf_penalty': [],  # Phase 2 metrics
        }
        self.constraint_history = []
        
        # ===== Phase 2: EALF Integration =====
        self.use_ealf = EALF_AVAILABLE
        self.ealf_manager = None
        if self.use_ealf:
            try:
                self.ealf_manager = EALFManager(state_dim, action_dim, n_vortex=3, hidden_dim=hidden_dim)
            except:
                self.use_ealf = False
        
        # ===== Phase 2: BLF Parameters =====
        self.use_blf = True
        self.blf_weight = 1.0  # BLF惩罚权重
        self.safe_distance = 12.0  # AUV间安全距离
        self.boundary_margin = 5.0  # 边界安全裕度
    
    @property
    def alpha(self):
        return self.log_alpha.exp()
    
    @property
    def lambda_lyap(self):
        return self.lambda_value
    
    @property
    def beta(self):
        return self.alpha.item()
    
    def update_turbulence_estimate(self, pos_current, pos_next, action):
        """
        Phase 1.5: 在线估计湍流强度
        通过比较实际位移与期望速度命令的差异来推断环境扰动
        turb = ||pos_next - pos_current - v_cmd * dt||
        """
        # action[0] -> speed, action[1] -> angle
        speed = 0.5 * (action[0] + 1) * (2.2 - 1.2) + 1.2  # V_min=1.2, V_max=2.2
        vx_cmd = speed * np.cos(action[1] * np.pi)
        vy_cmd = speed * np.sin(action[1] * np.pi)
        v_cmd = np.array([vx_cmd, vy_cmd])
        
        displacement = pos_next[:2] - pos_current[:2] if len(pos_next) >= 2 else np.zeros(2)
        turb_instant = np.linalg.norm(displacement - v_cmd)
        
        # EMA更新
        self.turb_estimate = self.turb_ema_beta * self.turb_estimate + (1 - self.turb_ema_beta) * turb_instant
        
        # 自适应alpha3
        if self.use_adaptive_alpha3:
            self.alpha3 = self.alpha3_base + self.alpha3_kappa * self.turb_estimate
            self.alpha3 = np.clip(self.alpha3, self.alpha3_base, self.alpha3_base * 5.0)
        
        return self.turb_estimate

    def select_action(self, state, deterministic=False):
        state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(device)
        with torch.no_grad():
            action = self.actor.get_action(state_tensor, deterministic)
        return action.cpu().numpy().flatten()
    
    def store_transition(self, state, action, reward, next_state, done=False):
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def compute_shaping_reward(self, state, action, next_state):
        """PBRS: r_shaped = r + L(s, π(s)) - γ·L(s', π(s'))
        Ng et al. 1999: 基于势函数的奖励整形保持最优策略不变
        Lyapunov L 是"不稳定代价"的cost-to-go，所以 Φ(s)=-L(s,π(s))
        F(s,s') = γΦ(s') - Φ(s) = L(s,π(s)) - γL(s',π(s'))
        当 L 下降时(系统趋于稳定)，F > 0，额外奖励
        当 L 上升时(系统不稳定)，F < 0，额外惩罚
        """
        if not self.use_pbrs:
            return 0.0
        with torch.no_grad():
            s = torch.FloatTensor(state.reshape(1, -1)).to(device)
            a = torch.FloatTensor(action.reshape(1, -1)).to(device)
            s_next = torch.FloatTensor(next_state.reshape(1, -1)).to(device)
            
            L_current = self.lyapunov_critic(s, a).item()
            # 用当前策略在 s' 上的动作
            a_next = self.actor.get_action(s_next, deterministic=True)
            L_next = self.lyapunov_critic(s_next, a_next).item()
            
            shaping = L_current - self.discount * L_next
        # 裁剪防止极端值
        return float(np.clip(shaping, -5.0, 5.0))
    
    def train(self):
        if len(self.replay_buffer) < self.batch_size:
            return 0.0, 0.0, self.lambda_value, self.alpha.item()
        
        self.total_it += 1
        state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size)
        state = torch.FloatTensor(state).to(device)
        action = torch.FloatTensor(action).to(device)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(device)
        next_state = torch.FloatTensor(next_state).to(device)
        done = torch.FloatTensor(done).unsqueeze(1).to(device)
        
        # 1. Update Q Critic
        q_loss = self._update_q_critic(state, action, reward, next_state, done)
        
        # 2. Update Lyapunov Critic
        lyap_loss = 0.0
        if self.use_lyapunov:
            lyap_loss = self._update_lyapunov(state, action, reward, next_state, done)
        
        # 3. Compute constraint
        constraint_info = self._compute_constraint(state, action, reward, next_state)
        
        # 4. Update lambda
        if self.use_lyapunov:
            self._update_lambda(constraint_info)
        
        # 5. Update Actor
        actor_loss = self._update_actor(state, constraint_info)
        
        # 6. Update alpha
        if self.auto_alpha:
            self._update_alpha(state)
        
        # 7. Soft update
        self._soft_update()
        
        # 8. Record
        self._record(actor_loss, q_loss, lyap_loss, constraint_info)
        
        return actor_loss, lyap_loss, self.lambda_value, self.alpha.item()
    
    def _update_q_critic(self, state, action, reward, next_state, done):
        with torch.no_grad():
            next_action, next_log_prob, _ = self.actor.sample(next_state)
            target_q1, target_q2 = self.q_critic_target(next_state, next_action)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_prob
            target_q = reward + (1 - done) * self.discount * target_q
        
        q1, q2 = self.q_critic(state, action)
        q_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        
        self.q_critic_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_critic.parameters(), 1.0)
        self.q_critic_optimizer.step()
        return q_loss.item()
    
    def _compute_cost(self, state, reward):
        """Multi-objective cost: tracking + safety
        - tracking_cost: 到目标SN的归一化距离（轻权重，让Lyapunov保持活跃）
        - collision_cost: AUV间距过近时激活（让Lyapunov负责安全）
        分工: Q-Critic负责任务回报, Lyapunov-Critic负责安全+平滑
        """
        # 1. Tracking cost: distance to target SN (normalized)
        target_rel = state[:, 2:4]  # 对2AUV: idx 2,3 是目标SN相对位置(归一化)
        tracking_cost = torch.norm(target_rel, dim=1, keepdim=True)
        
        # 2. Safety cost: inter-AUV collision proximity
        other_auv_rel = state[:, 0:2]  # idx 0,1 是其他AUV相对位置(归一化)
        other_dist = torch.norm(other_auv_rel, dim=1, keepdim=True)
        # 15m / sqrt(200^2+200^2) ≈ 0.053, 在此距离内激活安全代价
        safe_threshold = 0.055
        collision_cost = F.relu(safe_threshold - other_dist) * 5.0
        
        cost = tracking_cost + collision_cost
        return cost

    def _update_lyapunov(self, state, action, reward, next_state, done):
        cost = self._compute_cost(state, reward)
        with torch.no_grad():
            next_action, _, _ = self.actor.sample(next_state)
            target_L = self.lyapunov_target(next_state, next_action)
            target_L = cost + self.discount * target_L * (1 - done)
            target_L = torch.clamp(target_L, 0, 100)
        
        current_L = self.lyapunov_critic(state, action)
        lyap_loss = F.smooth_l1_loss(current_L, target_L)
        
        self.lyapunov_optimizer.zero_grad()
        lyap_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.lyapunov_critic.parameters(), 1.0)
        self.lyapunov_optimizer.step()
        return lyap_loss.item()
    
    def _compute_blf_penalty(self, state):
        """
        Phase 2: 计算屏障Lyapunov函数惩罚
        BLF(h) = -log(1 - (h/h_max)^2)
        当h接近h_max时，惩罚趋向无穷大
        """
        if not self.use_blf:
            return torch.zeros(state.shape[0], 1, device=device)
        
        # 碰撞避免约束: h = d_safe - ||p_i - p_j||
        other_auv_rel = state[:, 0:2]
        other_dist_norm = torch.norm(other_auv_rel, dim=1, keepdim=True)
        # 反归一化: 实际距离 ≈ norm * sqrt(200^2+200^2) ≈ norm * 283
        border_diag = 283.0
        other_dist = other_dist_norm * border_diag
        
        # h_coll = d_safe - dist, 当dist < d_safe时h > 0
        h_coll = self.safe_distance - other_dist
        h_max_coll = self.safe_distance
        
        # BLF: -log(1 - (h/h_max)^2), 只在h > 0时激活
        h_ratio = torch.clamp(h_coll / h_max_coll, -0.99, 0.99)
        blf_coll = torch.where(
            h_coll > 0,
            -torch.log(1 - h_ratio ** 2 + 1e-6),
            torch.zeros_like(h_coll)
        )
        
        # 边界约束 (从state获取位置信息)
        self_pos = state[:, 4:6]  # idx 4,5 是自身位置(归一化)
        pos_denorm = self_pos * border_diag / np.sqrt(2)  # 近似反归一化
        
        # 边界BLF: 当接近边界时惩罚
        margin_norm = self.boundary_margin / border_diag * np.sqrt(2)
        h_bound = torch.max(
            torch.stack([
                margin_norm - self_pos[:, 0:1],  # 左边界
                self_pos[:, 0:1] - (1 - margin_norm),  # 右边界 (假设归一化到[0,1])
                margin_norm - self_pos[:, 1:2],  # 下边界
                self_pos[:, 1:2] - (1 - margin_norm),  # 上边界
            ], dim=-1),
            dim=-1
        )[0]
        
        blf_bound = torch.where(
            h_bound > 0,
            -torch.log(1 - torch.clamp(h_bound / margin_norm, -0.99, 0.99) ** 2 + 1e-6),
            torch.zeros_like(h_bound)
        )
        
        total_blf = self.blf_weight * (blf_coll + blf_bound)
        return total_blf
    
    def _compute_constraint(self, state, action, reward, next_state):
        cost = self._compute_cost(state, reward)
        with torch.no_grad():
            next_action, _, _ = self.actor.sample(next_state)
            L_current = self.lyapunov_critic(state, action)
            L_next = self.lyapunov_critic(next_state, next_action)
            constraint = L_next - L_current + self.alpha3 * cost
            satisfied = (constraint <= 0).float()
            decay_rate = (L_current > L_next).float().mean().item()
        return {
            'constraint': constraint,
            'mean_constraint': constraint.mean().item(),
            'satisfaction_rate': satisfied.mean().item(),
            'lyapunov_decay_rate': decay_rate,
            'mean_L_current': L_current.mean().item(),
            'mean_L_next': L_next.mean().item(),
            # Pass data for differentiable actor update
            '_next_state': next_state,
            '_cost': cost.detach(),
            '_action_batch': action.detach().cpu().numpy() if isinstance(action, torch.Tensor) else action,
        }
    
    def _update_lambda(self, info):
        # EMA平滑的Lagrange乘子更新（双时间尺度）
        # Warmup: 前N步不更新lambda，等Lyapunov Critic训练稳定
        if self.total_it < self.lambda_warmup_steps:
            self.constraint_history.append(info['mean_constraint'])
            if len(self.constraint_history) > 100:
                self.constraint_history.pop(0)
            return
        
        ema_beta = 0.95
        if not hasattr(self, '_ema_constraint'):
            self._ema_constraint = info['mean_constraint']
        self._ema_constraint = ema_beta * self._ema_constraint + (1 - ema_beta) * info['mean_constraint']
        self.lambda_value += self.lambda_lr * self._ema_constraint
        self.lambda_value = np.clip(self.lambda_value, self.lambda_min, self.lambda_max)
        self.constraint_history.append(info['mean_constraint'])
        if len(self.constraint_history) > 100:
            self.constraint_history.pop(0)
    
    def _update_actor(self, state, constraint_info):
        new_action, log_prob, _ = self.actor.sample(state)
        
        # Task reward (maximize Q)
        q1, q2 = self.q_critic(state, new_action)
        task_loss = -torch.min(q1, q2).mean()
        
        # Entropy regularization
        entropy_loss = (self.alpha * log_prob).mean()
        
        # Lyapunov constraint — DIFFERENTIABLE through actor
        lyap_loss = torch.tensor(0.0, device=device)
        if self.use_lyapunov and not self.use_pbrs:
            # PBRS模式下跳过约束：Lyapunov信号已通过奖励整形传递给Q-Critic
            # L(s, a_new) with gradient through actor
            L_new = self.lyapunov_critic(state, new_action)
            
            # Compute differentiable constraint: L(s', π(s')) - L(s, a_old) + α₃·cost
            # L(s, a_old) is detached (from replay buffer action), but L(s', π(s'))
            # must flow gradient through π to guide actor toward Lyapunov-decreasing actions
            with torch.no_grad():
                L_current_detached = self.lyapunov_critic(
                    state, torch.FloatTensor(constraint_info['_action_batch']).to(device)
                ) if '_action_batch' in constraint_info else self.lyapunov_critic(state, new_action).detach()
                cost_detached = constraint_info.get('_cost', torch.zeros(1, device=device))
            
            # L(s', π_θ(s')) — gradient flows through actor
            next_state_batch = constraint_info['_next_state']
            next_action_new, _, _ = self.actor.sample(next_state_batch)
            L_next_differentiable = self.lyapunov_critic(next_state_batch, next_action_new)
            
            # Differentiable constraint: should be ≤ 0
            diff_constraint = L_next_differentiable - L_current_detached + self.alpha3 * cost_detached
            
            # Lyapunov loss = λ · E[ReLU(constraint)] + small L-regularization
            lyap_loss = self.lambda_value * F.relu(diff_constraint).mean()
            lyap_loss += 0.005 * L_new.mean()  # mild regularization to keep L bounded
            lyap_loss = lyap_loss * self.lyapunov_weight  # CBF+PPC模式下降低权重
        
        # Phase 2: BLF penalty for hard constraints
        blf_loss = torch.tensor(0.0, device=device)
        if self.use_blf:
            blf_penalty = self._compute_blf_penalty(state)
            blf_loss = 0.1 * blf_penalty.mean()  # 软化BLF惩罚
        
        # Action regularization
        action_reg = 0.01 * (new_action ** 2).mean()
        
        actor_loss = task_loss + entropy_loss + lyap_loss + blf_loss + action_reg
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        return actor_loss.item()
    
    def _update_alpha(self, state):
        with torch.no_grad():
            _, log_prob, _ = self.actor.sample(state)
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        # 防止alpha爆炸
        if self.alpha_max is not None:
            with torch.no_grad():
                self.log_alpha.clamp_(max=np.log(self.alpha_max))
    
    def _soft_update(self):
        for p, tp in zip(self.q_critic.parameters(), self.q_critic_target.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        for p, tp in zip(self.lyapunov_critic.parameters(), self.lyapunov_target.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
    
    def _record(self, actor_loss, q_loss, lyap_loss, info):
        self.training_metrics['actor_loss'].append(actor_loss)
        self.training_metrics['q_loss'].append(q_loss)
        self.training_metrics['lyapunov_loss'].append(lyap_loss)
        self.training_metrics['lyapunov_constraint'].append(info['mean_constraint'])
        self.training_metrics['lambda_value'].append(self.lambda_value)
        self.training_metrics['alpha_value'].append(self.alpha.item())
        self.training_metrics['constraint_satisfaction_rate'].append(info['satisfaction_rate'])
        if 'lyapunov_decay_rate' not in self.training_metrics:
            self.training_metrics['lyapunov_decay_rate'] = []
        self.training_metrics['lyapunov_decay_rate'].append(info.get('lyapunov_decay_rate', 0.0))
    
    def get_stability_metrics(self):
        if not self.training_metrics['lyapunov_constraint']:
            return 0.0, 0.0, 0.0
        recent = self.training_metrics['lyapunov_constraint'][-100:]
        avg = np.mean(recent)
        violation = np.mean([c > 0 for c in recent])
        return avg, violation, 1.0 - violation
    
    def get_lyapunov_satisfaction_rate(self):
        if not self.training_metrics['constraint_satisfaction_rate']:
            return 0.0
        return np.mean(self.training_metrics['constraint_satisfaction_rate'][-100:])
    
    def is_stable_common(self, state, action=None):
        return self.is_stable(state, action)
    
    def save(self, path, episode, idx):
        prefix = f"{path}LyapSAC_{idx}_{episode}"
        torch.save(self.actor.state_dict(), f"{prefix}_actor.pth")
        torch.save(self.q_critic.state_dict(), f"{prefix}_q_critic.pth")
        torch.save(self.q_critic_target.state_dict(), f"{prefix}_q_target.pth")
        torch.save(self.lyapunov_critic.state_dict(), f"{prefix}_lyap_critic.pth")
        torch.save(self.lyapunov_target.state_dict(), f"{prefix}_lyap_target.pth")
        torch.save({
            'lambda_value': self.lambda_value,
            'log_alpha': self.log_alpha.item(),
            'alpha3': self.alpha3,
            'alpha3_base': self.alpha3_base,
            'turb_estimate': self.turb_estimate,
            'total_it': self.total_it,
            'use_pbrs': self.use_pbrs,
        }, f"{prefix}_params.pth")
    
    def load(self, path, episode, idx):
        prefix = f"{path}LyapSAC_{idx}_{episode}"
        self.actor.load_state_dict(torch.load(f"{prefix}_actor.pth", map_location=device, weights_only=False))
        self.q_critic.load_state_dict(torch.load(f"{prefix}_q_critic.pth", map_location=device, weights_only=False))
        self.q_critic_target.load_state_dict(torch.load(f"{prefix}_q_target.pth", map_location=device, weights_only=False))
        self.lyapunov_critic.load_state_dict(torch.load(f"{prefix}_lyap_critic.pth", map_location=device, weights_only=False))
        self.lyapunov_target.load_state_dict(torch.load(f"{prefix}_lyap_target.pth", map_location=device, weights_only=False))
        params = torch.load(f"{prefix}_params.pth", map_location=device, weights_only=False)
        self.lambda_value = params['lambda_value']
        self.log_alpha = torch.tensor(params['log_alpha'], device=device, requires_grad=True)
        if hasattr(self, 'alpha_optimizer'):
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.alpha_optimizer.defaults['lr'])
        self.alpha3 = params.get('alpha3', self.alpha3)
        self.alpha3_base = params.get('alpha3_base', self.alpha3)
        self.turb_estimate = params.get('turb_estimate', 0.0)
        self.total_it = params.get('total_it', 0)


# 兼容性别名
LyapunovTD3 = LyapunovSAC
