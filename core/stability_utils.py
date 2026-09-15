# stability_utils.py  
# ----------------------------------------  
# Common stability evaluation utilities  
# ----------------------------------------  
import numpy as np  
import torch  
  
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  
  
  
class StabilityEvaluator:  
    """  
    通用稳定性评估器  
    可用于TD3和LAC的公平对比  
    """  
    def __init__(self, history_len=50):  
        self.history_len = history_len  
        self.state_history = []  
        self.action_history = []  
        self.reward_history = []  
          
    def reset(self):  
        """重置历史记录"""  
        self.state_history = []  
        self.action_history = []  
        self.reward_history = []  
      
    def update(self, state, action, reward):  
        """更新历史记录"""  
        self.state_history.append(state.copy() if isinstance(state, np.ndarray) else state)  
        self.action_history.append(action.copy() if isinstance(action, np.ndarray) else action)  
        self.reward_history.append(reward)  
          
        # 保持固定长度  
        if len(self.state_history) > self.history_len:  
            self.state_history.pop(0)  
            self.action_history.pop(0)  
            self.reward_history.pop(0)  
      
    def compute_stability(self):  
        """  
        计算通用稳定性指标  
        基于：  
        1. 动作平滑度（动作变化的方差）  
        2. 状态轨迹平滑度  
        3. 奖励稳定性  
          
        返回值在 [0, 1] 之间，越高越稳定  
        """  
        if len(self.action_history) < 3:  
            return 0.5  # 数据不足时返回中性值  
          
        # 1. 动作平滑度 (动作变化越小越稳定)  
        actions = np.array(self.action_history)  
        action_diff = np.diff(actions, axis=0)  
        action_smoothness = 1.0 / (1.0 + np.var(action_diff))  
          
        # 2. 状态轨迹平滑度  
        states = np.array(self.state_history)  
        state_diff = np.diff(states, axis=0)  
        state_smoothness = 1.0 / (1.0 + np.var(state_diff))  
          
        # 3. 奖励稳定性 (奖励波动越小越稳定)  
        rewards = np.array(self.reward_history)  
        reward_stability = 1.0 / (1.0 + np.var(rewards) / (np.abs(np.mean(rewards)) + 1e-6))  
          
        # 综合稳定性分数  
        stability = 0.4 * action_smoothness + 0.4 * state_smoothness + 0.2 * reward_stability  
          
        return np.clip(stability, 0, 1)  
      
    def is_stable(self, threshold=0.3):  
        """判断当前是否稳定"""  
        return self.compute_stability() >= threshold  
  
  
class LyapunovStabilityEvaluator:
    """
    基于Lyapunov函数值的稳定性评估器
    利用训练好的Lyapunov Critic在评估轨迹上计算真正的稳定性指标
    """
    def __init__(self):
        self.L_values = []
        self.decay_count = 0
        self.total_count = 0
    
    def reset(self):
        self.L_values = []
        self.decay_count = 0
        self.total_count = 0
    
    def update(self, L_current, L_next):
        """记录连续两步的Lyapunov值"""
        self.L_values.append(L_current)
        self.total_count += 1
        if L_next < L_current:
            self.decay_count += 1
    
    def get_decay_rate(self):
        """Lyapunov衰减率 = L值单调递减的比率"""
        if self.total_count == 0:
            return 0.5
        return self.decay_count / self.total_count
    
    def get_mean_L(self):
        """平均Lyapunov函数值"""
        if not self.L_values:
            return 0.0
        return float(np.mean(self.L_values))
    
    def get_L_trend(self):
        """Lyapunov值的趋势（负=衰减=好）"""
        if len(self.L_values) < 2:
            return 0.0
        L_arr = np.array(self.L_values)
        diffs = np.diff(L_arr)
        return float(np.mean(diffs))


def compute_lyapunov_stability(lyapunov_critic, states, actions, next_states, next_actions):
    """
    使用训练好的Lyapunov Critic批量计算稳定性
    返回: (衰减率, 平均约束违反量, 平均L值)
    """
    with torch.no_grad():
        if isinstance(states, np.ndarray):
            states = torch.FloatTensor(states).to(device)
        if isinstance(actions, np.ndarray):
            actions = torch.FloatTensor(actions).to(device)
        if isinstance(next_states, np.ndarray):
            next_states = torch.FloatTensor(next_states).to(device)
        if isinstance(next_actions, np.ndarray):
            next_actions = torch.FloatTensor(next_actions).to(device)
        
        L_current = lyapunov_critic(states, actions)
        L_next = lyapunov_critic(next_states, next_actions)
        
        decay_rate = (L_next < L_current).float().mean().item()
        delta_L = (L_next - L_current).mean().item()
        mean_L = L_current.mean().item()
    
    return decay_rate, delta_L, mean_L


def compute_instant_stability(state, action, next_state, next_action):  
    """  
    计算瞬时稳定性（单步）  
    基于状态和动作的变化幅度  
    """  
    state_change = np.linalg.norm(next_state - state)  
    action_change = np.linalg.norm(next_action - action)  
      
    # 归一化变化量  
    state_stability = 1.0 / (1.0 + state_change)  
    action_stability = 1.0 / (1.0 + action_change)  
      
    return 0.5 * state_stability + 0.5 * action_stability  
