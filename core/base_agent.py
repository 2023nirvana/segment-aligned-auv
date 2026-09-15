# base_agent.py
# ----------------------------------------
# 统一的算法基类和指标接口
# 用于 TD3, SAC, Lyapunov-SAC 等算法的公平对比
# ----------------------------------------
import numpy as np
import torch
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from stability_utils import StabilityEvaluator, compute_instant_stability

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainingMetrics:
    """统一的训练指标数据类"""
    # 基础指标 (所有算法必须提供)
    episode_reward: float = 0.0
    actor_loss: float = 0.0
    critic_loss: float = 0.0
    
    # 稳定性指标 (通用)
    stability_score: float = 0.0
    action_smoothness: float = 0.0
    state_smoothness: float = 0.0
    
    # 任务指标
    data_collection_count: int = 0
    collision_count: int = 0
    sum_rate: float = 0.0
    energy_consumption: float = 0.0
    
    # Lyapunov特有指标 (可选)
    lyapunov_loss: float = 0.0
    lyapunov_constraint: float = 0.0
    constraint_satisfaction_rate: float = 0.0
    lambda_value: float = 0.0
    
    # SAC特有指标 (可选)
    entropy: float = 0.0
    alpha_value: float = 0.0
    
    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            'episode_reward': self.episode_reward,
            'actor_loss': self.actor_loss,
            'critic_loss': self.critic_loss,
            'stability_score': self.stability_score,
            'action_smoothness': self.action_smoothness,
            'state_smoothness': self.state_smoothness,
            'data_collection_count': self.data_collection_count,
            'collision_count': self.collision_count,
            'sum_rate': self.sum_rate,
            'energy_consumption': self.energy_consumption,
            'lyapunov_loss': self.lyapunov_loss,
            'lyapunov_constraint': self.lyapunov_constraint,
            'constraint_satisfaction_rate': self.constraint_satisfaction_rate,
            'lambda_value': self.lambda_value,
            'entropy': self.entropy,
            'alpha_value': self.alpha_value,
        }


@dataclass
class EvaluationMetrics:
    """统一的评估指标数据类 - 用于算法对比"""
    # 核心性能指标
    avg_reward: float = 0.0
    std_reward: float = 0.0
    
    # 稳定性指标 (公平对比的核心)
    avg_stability: float = 0.0
    std_stability: float = 0.0
    avg_action_smoothness: float = 0.0
    avg_state_smoothness: float = 0.0
    
    # 任务完成指标
    avg_data_collection: float = 0.0
    avg_collision: float = 0.0
    avg_sum_rate: float = 0.0
    avg_energy: float = 0.0
    
    # 收敛指标
    convergence_episode: int = -1  # 收敛到稳定状态的episode
    final_performance: float = 0.0  # 最后N个episode的平均性能
    
    def to_dict(self) -> Dict:
        return self.__dict__.copy()


class BaseAgent(ABC):
    """
    统一的强化学习算法基类
    
    所有算法（TD3, SAC, Lyapunov-SAC）必须实现这个接口，
    以确保公平的对比评估
    """
    
    def __init__(self, state_dim: int, action_dim: int, **kwargs):
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 统一的稳定性评估器 (所有算法共用同一套评估标准)
        self.stability_evaluator = StabilityEvaluator(history_len=50)
        
        # 状态跟踪
        self.last_state: Optional[np.ndarray] = None
        self.last_action: Optional[np.ndarray] = None
        
        # 训练计数器
        self.total_it = 0
        
        # 算法名称 (子类必须设置)
        self.algorithm_name = "BaseAgent"
    
    @abstractmethod
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """选择动作"""
        pass
    
    @abstractmethod
    def store_transition(self, state: np.ndarray, action: np.ndarray, 
                        reward: float, next_state: np.ndarray, done: bool):
        """存储经验"""
        pass
    
    @abstractmethod
    def train(self) -> Tuple:
        """
        训练一步，返回损失值
        
        Returns:
            Tuple: (actor_loss, critic_loss, ...)
            具体返回值根据算法不同可能有所不同，但前两个必须是actor和critic loss
        """
        pass
    
    @abstractmethod
    def save(self, path: str, episode: int, idx: int):
        """保存模型"""
        pass
    
    @abstractmethod
    def load(self, path: str, episode: int, idx: int):
        """加载模型"""
        pass
    
    # ==================== 统一的稳定性接口 ====================
    
    def reset_stability(self):
        """重置稳定性评估器 - 每个episode开始时调用"""
        self.stability_evaluator.reset()
        self.last_state = None
        self.last_action = None
    
    def update_stability(self, state: np.ndarray, action: np.ndarray, reward: float):
        """
        更新稳定性历史
        
        这个方法被所有算法调用，确保使用相同的稳定性计算方式
        """
        self.stability_evaluator.update(state, action, reward)
        self.last_state = state.copy() if isinstance(state, np.ndarray) else np.array(state)
        self.last_action = action.copy() if isinstance(action, np.ndarray) else np.array(action)
    
    def get_stability(self) -> float:
        """
        获取当前稳定性分数
        
        返回值在 [0, 1] 之间，越高越稳定
        这个方法对所有算法使用相同的计算方式，确保公平对比
        """
        return self.stability_evaluator.compute_stability()
    
    def get_action_smoothness(self) -> float:
        """获取动作平滑度"""
        if len(self.stability_evaluator.action_history) < 3:
            return 0.5
        actions = np.array(self.stability_evaluator.action_history)
        action_diff = np.diff(actions, axis=0)
        return 1.0 / (1.0 + np.var(action_diff))
    
    def get_state_smoothness(self) -> float:
        """获取状态轨迹平滑度"""
        if len(self.stability_evaluator.state_history) < 3:
            return 0.5
        states = np.array(self.stability_evaluator.state_history)
        state_diff = np.diff(states, axis=0)
        return 1.0 / (1.0 + np.var(state_diff))
    
    def is_stable(self, state: np.ndarray, action: Optional[np.ndarray] = None, 
                  threshold: float = 0.3) -> bool:
        """
        检查瞬时稳定性
        
        这个方法对所有算法使用相同的判断标准
        """
        if self.last_state is None or self.last_action is None:
            return True
        
        if action is None:
            action = self.select_action(state, deterministic=True)
        
        instant_stability = compute_instant_stability(
            self.last_state, self.last_action, state, action
        )
        return instant_stability > threshold
    
    # ==================== 统一的指标收集接口 ====================
    
    def get_training_info(self) -> Dict:
        """
        获取当前训练信息
        
        子类可以覆盖此方法来添加算法特有的指标
        """
        return {
            'algorithm': self.algorithm_name,
            'total_iterations': self.total_it,
            'stability_score': self.get_stability(),
            'action_smoothness': self.get_action_smoothness(),
            'state_smoothness': self.get_state_smoothness(),
        }
    
    def get_algorithm_specific_metrics(self) -> Dict:
        """
        获取算法特有的指标
        
        子类应该覆盖此方法来返回算法特有的指标
        例如: Lyapunov约束满足率, SAC的熵等
        """
        return {}


class UnifiedMetricsTracker:
    """
    统一的指标追踪器
    
    用于在训练和评估过程中收集和记录所有算法的指标
    """
    
    def __init__(self, algorithm_name: str):
        self.algorithm_name = algorithm_name
        self.reset()
    
    def reset(self):
        """重置所有指标"""
        self.history = {
            # 基础指标
            'episode_rewards': [],
            'actor_losses': [],
            'critic_losses': [],
            
            # 稳定性指标 (核心对比指标)
            'stability_scores': [],
            'action_smoothness': [],
            'state_smoothness': [],
            
            # 任务指标
            'data_collection_counts': [],
            'collision_counts': [],
            'sum_rates': [],
            'energy_consumptions': [],
            
            # Lyapunov特有
            'lyapunov_losses': [],
            'lyapunov_constraints': [],
            'constraint_satisfaction_rates': [],
            'lambda_values': [],
            
            # SAC特有
            'entropies': [],
            'alpha_values': [],
        }
    
    def record_episode(self, metrics: TrainingMetrics):
        """记录一个episode的指标"""
        d = metrics.to_dict()
        
        self.history['episode_rewards'].append(d['episode_reward'])
        self.history['actor_losses'].append(d['actor_loss'])
        self.history['critic_losses'].append(d['critic_loss'])
        self.history['stability_scores'].append(d['stability_score'])
        self.history['action_smoothness'].append(d['action_smoothness'])
        self.history['state_smoothness'].append(d['state_smoothness'])
        self.history['data_collection_counts'].append(d['data_collection_count'])
        self.history['collision_counts'].append(d['collision_count'])
        self.history['sum_rates'].append(d['sum_rate'])
        self.history['energy_consumptions'].append(d['energy_consumption'])
        self.history['lyapunov_losses'].append(d['lyapunov_loss'])
        self.history['lyapunov_constraints'].append(d['lyapunov_constraint'])
        self.history['constraint_satisfaction_rates'].append(d['constraint_satisfaction_rate'])
        self.history['lambda_values'].append(d['lambda_value'])
        self.history['entropies'].append(d['entropy'])
        self.history['alpha_values'].append(d['alpha_value'])
    
    def get_summary(self, last_n: int = 20) -> EvaluationMetrics:
        """获取最近N个episode的汇总统计"""
        def safe_mean(arr):
            if len(arr) == 0:
                return 0.0
            recent = arr[-last_n:] if len(arr) >= last_n else arr
            return float(np.nanmean(recent))
        
        def safe_std(arr):
            if len(arr) == 0:
                return 0.0
            recent = arr[-last_n:] if len(arr) >= last_n else arr
            return float(np.nanstd(recent))
        
        return EvaluationMetrics(
            avg_reward=safe_mean(self.history['episode_rewards']),
            std_reward=safe_std(self.history['episode_rewards']),
            avg_stability=safe_mean(self.history['stability_scores']),
            std_stability=safe_std(self.history['stability_scores']),
            avg_action_smoothness=safe_mean(self.history['action_smoothness']),
            avg_state_smoothness=safe_mean(self.history['state_smoothness']),
            avg_data_collection=safe_mean(self.history['data_collection_counts']),
            avg_collision=safe_mean(self.history['collision_counts']),
            avg_sum_rate=safe_mean(self.history['sum_rates']),
            avg_energy=safe_mean(self.history['energy_consumptions']),
            final_performance=safe_mean(self.history['episode_rewards']),
        )
    
    def get_history(self) -> Dict:
        """获取完整的历史记录"""
        return self.history.copy()


def compare_algorithms(results: Dict[str, EvaluationMetrics]) -> Dict:
    """
    对比多个算法的性能
    
    Args:
        results: {算法名: EvaluationMetrics}
    
    Returns:
        对比结果字典
    """
    comparison = {}
    metrics_to_compare = [
        ('avg_reward', '平均奖励', True),  # (属性名, 显示名, 是否越高越好)
        ('avg_stability', '稳定性', True),
        ('avg_action_smoothness', '动作平滑度', True),
        ('avg_data_collection', '数据收集', True),
        ('avg_collision', '碰撞次数', False),
        ('avg_sum_rate', '总速率', True),
        ('avg_energy', '能耗', False),
    ]
    
    for metric_name, display_name, higher_better in metrics_to_compare:
        comparison[display_name] = {}
        
        values = {name: getattr(metrics, metric_name) for name, metrics in results.items()}
        
        # 找出最佳算法
        if higher_better:
            best_algo = max(values.keys(), key=lambda k: values[k])
        else:
            best_algo = min(values.keys(), key=lambda k: values[k])
        
        comparison[display_name]['values'] = values
        comparison[display_name]['best'] = best_algo
        comparison[display_name]['higher_better'] = higher_better
    
    return comparison
