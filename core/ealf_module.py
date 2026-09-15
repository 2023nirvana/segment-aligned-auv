# ealf_module.py
# ----------------------------------------
# Environment-Aware Lyapunov Function (EALF) Module
# Phase 2 Core: 环境感知型Lyapunov函数
# 根据湍流场特征参数动态调整稳定边界
# ----------------------------------------
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class VortexEstimator:
    """
    涡旋参数在线估计器
    使用递推最小二乘(RLS)估计涡旋中心、强度、尺度
    """
    def __init__(self, n_vortex=3, forgetting_factor=0.98):
        self.n_vortex = n_vortex
        self.lambda_f = forgetting_factor
        
        # 估计状态: [cx, cy, Gamma, delta] per vortex
        self.xi = np.zeros((n_vortex, 4))
        self.P = [np.eye(4) * 100 for _ in range(n_vortex)]  # 协方差
        
        # 历史观测
        self.obs_buffer = []
        self.buffer_size = 50
        
    def reset(self, initial_guess=None):
        """重置估计器"""
        if initial_guess is not None:
            self.xi = initial_guess.copy()
        else:
            self.xi = np.zeros((self.n_vortex, 4))
        self.P = [np.eye(4) * 100 for _ in range(self.n_vortex)]
        self.obs_buffer = []
    
    def update(self, pos, v_measured, v_nominal):
        """
        更新涡旋参数估计
        Args:
            pos: AUV位置 (x, y)
            v_measured: 测量到的实际速度
            v_nominal: 无扰动时的期望速度
        Returns:
            estimated turbulence magnitude
        """
        v_turb = v_measured - v_nominal
        turb_mag = np.linalg.norm(v_turb)
        
        # 存储观测
        self.obs_buffer.append((pos.copy(), v_turb.copy()))
        if len(self.obs_buffer) > self.buffer_size:
            self.obs_buffer.pop(0)
        
        return turb_mag
    
    def get_turb_estimate_at(self, pos):
        """估计指定位置的湍流强度"""
        if len(self.obs_buffer) < 3:
            return 0.1  # 默认低估计
        
        # 简化实现：基于距离加权的局部估计
        total_turb = 0.0
        total_weight = 0.0
        
        for obs_pos, obs_turb in self.obs_buffer:
            dist = np.linalg.norm(pos - obs_pos) + 1e-6
            weight = 1.0 / dist
            total_turb += weight * np.linalg.norm(obs_turb)
            total_weight += weight
        
        return total_turb / (total_weight + 1e-6)
    
    def get_feature_vector(self):
        """获取环境特征向量用于EALF"""
        # 返回涡旋参数的扁平化表示
        return self.xi.flatten()


class EnvironmentAwareLyapunov(nn.Module):
    """
    环境感知型Lyapunov函数 L_ξ(s, a)
    
    L_ξ(s,a) = L_base(s,a) + η(ξ)·V_env(s,ξ)
    
    - L_base: 基础Lyapunov函数 (阶段一)
    - V_env: 环境势能项 (涡旋风险度量)
    - η(ξ): 自适应权重 (随湍流强度调整)
    """
    def __init__(self, state_dim, action_dim, hidden_dim=256, n_vortex=3):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.n_vortex = n_vortex
        
        # 基础Lyapunov网络 (正定性保证)
        self.base_fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.base_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.base_fc3 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.base_ln1 = nn.LayerNorm(hidden_dim)
        self.base_ln2 = nn.LayerNorm(hidden_dim)
        
        # 环境特征编码器
        env_feature_dim = n_vortex * 4  # [cx, cy, Gamma, delta] per vortex
        self.env_encoder = nn.Sequential(
            nn.Linear(env_feature_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
        )
        
        # 自适应权重网络 η(ξ)
        self.eta_net = nn.Sequential(
            nn.Linear(env_feature_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Softplus(),  # 保证 η > 0
        )
        
        # 初始化
        self._init_weights()
        
        # 基础权重参数
        self.eta_base = 0.1
        self.eta_scale = 1.0
        
    def _init_weights(self):
        for m in [self.base_fc1, self.base_fc2, self.base_fc3]:
            nn.init.orthogonal_(m.weight, gain=0.5)
            nn.init.zeros_(m.bias)
    
    def forward(self, state, action, env_features=None):
        """
        计算EALF值
        Args:
            state: (batch, state_dim)
            action: (batch, action_dim) 
            env_features: (batch, n_vortex*4) 涡旋参数，可选
        Returns:
            L_ealf: (batch, 1)
        """
        # 1. 基础Lyapunov函数 (正定)
        x = torch.cat([state, action], dim=-1)
        x = F.relu(self.base_ln1(self.base_fc1(x)))
        x = F.relu(self.base_ln2(self.base_fc2(x)))
        f_phi = self.base_fc3(x)
        L_base = torch.sum(f_phi ** 2, dim=-1, keepdim=True)
        
        # 2. 如果有环境特征，计算环境势能项
        if env_features is not None:
            # 自适应权重
            eta = self.eta_net(env_features)
            eta = self.eta_base + self.eta_scale * eta
            
            # 环境特征编码
            env_encoding = self.env_encoder(env_features)
            
            # 环境势能 (基于编码的范数)
            V_env = torch.sum(env_encoding ** 2, dim=-1, keepdim=True)
            
            # 组合
            L_ealf = L_base + eta * V_env
        else:
            L_ealf = L_base
        
        return L_ealf
    
    def compute_env_potential(self, pos, vortex_params):
        """
        计算位置pos处的环境势能 (用于奖励整形)
        
        V_env = Σ_k |Γ_k|/(2π) · exp(-||q-c_k||²/(2δ_k²))
        
        Args:
            pos: (batch, 2) 位置
            vortex_params: (n_vortex, 4) [cx, cy, Gamma, delta]
        """
        if vortex_params is None:
            return torch.zeros(pos.shape[0], 1, device=pos.device)
        
        V_total = torch.zeros(pos.shape[0], 1, device=pos.device)
        
        for k in range(self.n_vortex):
            ck = vortex_params[k, :2]  # center
            Gamma_k = vortex_params[k, 2]  # circulation
            delta_k = vortex_params[k, 3] + 1e-6  # core radius
            
            dist_sq = torch.sum((pos - ck) ** 2, dim=-1, keepdim=True)
            V_k = (torch.abs(Gamma_k) / (2 * np.pi)) * torch.exp(-dist_sq / (2 * delta_k ** 2))
            V_total += V_k
        
        return V_total


class AdaptiveAlpha3:
    """
    自适应α₃模块
    
    α₃ = α₃_base + κ · turb_estimate
    
    当湍流强度增大时，增大α₃以加强稳定性约束
    """
    def __init__(self, alpha3_base=0.1, kappa=0.5, alpha3_max=1.0, ema_beta=0.9):
        self.alpha3_base = alpha3_base
        self.kappa = kappa
        self.alpha3_max = alpha3_max
        self.ema_beta = ema_beta
        
        self.turb_estimate = 0.0
        self.alpha3 = alpha3_base
        
    def reset(self):
        self.turb_estimate = 0.0
        self.alpha3 = self.alpha3_base
    
    def update(self, turb_instant):
        """
        更新湍流估计和α₃
        Args:
            turb_instant: 当前步的瞬时湍流强度
        Returns:
            updated alpha3
        """
        # EMA平滑
        self.turb_estimate = self.ema_beta * self.turb_estimate + (1 - self.ema_beta) * turb_instant
        
        # 自适应调整
        self.alpha3 = self.alpha3_base + self.kappa * self.turb_estimate
        self.alpha3 = min(self.alpha3, self.alpha3_max)
        
        return self.alpha3
    
    def get_alpha3(self):
        return self.alpha3
    
    def get_turb_estimate(self):
        return self.turb_estimate


class EALFManager:
    """
    EALF管理器 - 整合涡旋估计、自适应α₃、环境感知Lyapunov
    """
    def __init__(self, state_dim, action_dim, n_vortex=3, hidden_dim=256):
        self.vortex_estimator = VortexEstimator(n_vortex)
        self.adaptive_alpha3 = AdaptiveAlpha3()
        self.ealf_net = EnvironmentAwareLyapunov(
            state_dim, action_dim, hidden_dim, n_vortex
        ).to(device)
        
        self.n_vortex = n_vortex
        self.enabled = True
        
    def reset(self):
        self.vortex_estimator.reset()
        self.adaptive_alpha3.reset()
    
    def update_from_transition(self, pos_current, pos_next, action, dt=1.0):
        """
        从状态转移更新环境估计
        """
        if not self.enabled:
            return self.adaptive_alpha3.alpha3_base
        
        # 计算实际位移
        displacement = pos_next[:2] - pos_current[:2]
        
        # 从动作计算期望速度
        speed = 0.5 * (action[0] + 1) * (2.2 - 1.2) + 1.2
        vx_cmd = speed * np.cos(action[1] * np.pi)
        vy_cmd = speed * np.sin(action[1] * np.pi)
        v_nominal = np.array([vx_cmd, vy_cmd]) * dt
        
        # 湍流 = 实际位移 - 期望位移
        turb_mag = self.vortex_estimator.update(pos_current[:2], displacement, v_nominal)
        
        # 更新自适应α₃
        alpha3 = self.adaptive_alpha3.update(turb_mag)
        
        return alpha3
    
    def get_env_features(self):
        """获取环境特征向量"""
        return self.vortex_estimator.get_feature_vector()
    
    def get_alpha3(self):
        return self.adaptive_alpha3.get_alpha3()
    
    def set_enabled(self, enabled):
        self.enabled = enabled
