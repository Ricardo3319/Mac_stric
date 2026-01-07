"""
Barrier Reward Function: 障碍奖励函数

核心设计理念:
- 传统线性奖励函数在处理硬约束时存在梯度消失问题
- 障碍函数借鉴控制理论中的CBF (Control Barrier Function)
- 在SLO边界附近产生指数级增长的惩罚梯度

奖励结构:
- 成功区 (slack >= 0): R = R_goodput + λ * log(1 + η * slack)
- 违约区 (slack < 0): R = -β * exp(γ * |slack|)
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class BarrierRewardConfig:
    """障碍奖励函数配置"""
    
    # 基础吞吐奖励 (任务按时完成时的固定正奖励)
    r_goodput: float = 1.0
    
    # 安全裕度奖励参数
    # lambda: 提前完成的奖励系数
    lambda_slack: float = 0.1
    # eta: 控制对数曲线的斜率
    eta: float = 0.1
    
    # 指数障碍惩罚参数
    # beta: 惩罚基础系数 (控制惩罚量级)
    beta: float = 10.0
    # gamma: 指数增长率 (控制惩罚陡峭程度)
    gamma: float = 0.5
    
    # 数值稳定性参数
    # 最小奖励值 (防止梯度爆炸)
    r_min: float = -1000.0
    # 最大松弛时间 (超过此值不再增加奖励)
    max_slack_bonus: float = 1000.0
    
    def validate(self):
        """验证参数合理性"""
        assert self.r_goodput > 0, "基础奖励必须为正"
        assert self.beta > 0, "惩罚系数必须为正"
        assert self.gamma > 0, "指数增长率必须为正"
        assert self.r_min < 0, "最小奖励必须为负"


def calculate_barrier_reward(
    latency: float,
    deadline: float,
    config: Optional[BarrierRewardConfig] = None
) -> float:
    """
    计算障碍奖励
    
    核心公式:
    - slack >= 0: R = R_goodput + λ * log(1 + η * slack)
    - slack < 0: R = -β * exp(γ * |slack|)
    
    Args:
        latency: 任务完成延迟 (微秒)
        deadline: 任务截止时间 (微秒)  
        config: 奖励函数配置
        
    Returns:
        奖励值
    """
    if config is None:
        config = BarrierRewardConfig()
    
    slack = deadline - latency
    
    if slack >= 0:
        # 成功区: 对数奖励鼓励保留松弛时间余量
        # 凹函数特性: 收益递减，防止过度优化非紧急任务
        slack_capped = min(slack, config.max_slack_bonus)
        bonus = config.lambda_slack * np.log(1 + config.eta * slack_capped)
        return config.r_goodput + bonus
    else:
        # 违约区: 指数级障碍惩罚
        # 梯度分析: ∂R/∂L = -βγ * exp(γ(L-D))
        # 当L→D⁺时，梯度迅速增大，产生强烈的"推力"
        penalty = config.beta * np.exp(config.gamma * abs(slack))
        return max(-penalty, config.r_min)


def calculate_barrier_reward_batch(
    latencies: np.ndarray,
    deadlines: np.ndarray,
    config: Optional[BarrierRewardConfig] = None
) -> np.ndarray:
    """
    批量计算障碍奖励 (向量化版本)
    
    Args:
        latencies: 延迟数组 (N,)
        deadlines: 截止时间数组 (N,)
        config: 奖励函数配置
        
    Returns:
        奖励数组 (N,)
    """
    if config is None:
        config = BarrierRewardConfig()
    
    slacks = deadlines - latencies
    rewards = np.zeros_like(slacks, dtype=np.float64)
    
    # 成功区
    success_mask = slacks >= 0
    slacks_success = np.clip(slacks[success_mask], 0, config.max_slack_bonus)
    rewards[success_mask] = (
        config.r_goodput + 
        config.lambda_slack * np.log(1 + config.eta * slacks_success)
    )
    
    # 违约区
    fail_mask = ~success_mask
    penalties = config.beta * np.exp(config.gamma * np.abs(slacks[fail_mask]))
    rewards[fail_mask] = np.maximum(-penalties, config.r_min)
    
    return rewards


class BarrierRewardFunction:
    """
    障碍奖励函数类
    
    封装障碍奖励计算逻辑，支持:
    - 单个任务奖励计算
    - 批量任务奖励计算
    - 梯度分析
    - 参数敏感性分析
    """
    
    def __init__(self, config: Optional[BarrierRewardConfig] = None):
        """
        初始化障碍奖励函数
        
        Args:
            config: 奖励函数配置
        """
        self.config = config or BarrierRewardConfig()
        self.config.validate()
        
        # 统计信息
        self.total_calls = 0
        self.success_count = 0
        self.violation_count = 0
        self.total_reward = 0.0
    
    def __call__(
        self, 
        latency: float, 
        deadline: float
    ) -> float:
        """
        计算单个任务的障碍奖励
        
        Args:
            latency: 任务完成延迟
            deadline: 任务截止时间
            
        Returns:
            奖励值
        """
        reward = calculate_barrier_reward(latency, deadline, self.config)
        
        # 更新统计
        self.total_calls += 1
        if latency <= deadline:
            self.success_count += 1
        else:
            self.violation_count += 1
        self.total_reward += reward
        
        return reward
    
    def compute_batch(
        self,
        latencies: np.ndarray,
        deadlines: np.ndarray
    ) -> np.ndarray:
        """
        批量计算障碍奖励
        
        Args:
            latencies: 延迟数组
            deadlines: 截止时间数组
            
        Returns:
            奖励数组
        """
        rewards = calculate_barrier_reward_batch(latencies, deadlines, self.config)
        
        # 更新统计
        self.total_calls += len(latencies)
        self.success_count += np.sum(latencies <= deadlines)
        self.violation_count += np.sum(latencies > deadlines)
        self.total_reward += np.sum(rewards)
        
        return rewards
    
    def gradient_at_slack(self, slack: float) -> float:
        """
        计算奖励函数在指定松弛时间处的梯度
        
        ∂R/∂slack = λη / (1 + η*slack)  if slack >= 0
                  = βγ * exp(γ*|slack|)  if slack < 0
        
        Args:
            slack: 松弛时间
            
        Returns:
            梯度值 (正值表示增加slack会增加奖励)
        """
        if slack >= 0:
            return (self.config.lambda_slack * self.config.eta / 
                    (1 + self.config.eta * slack))
        else:
            return (self.config.beta * self.config.gamma * 
                    np.exp(self.config.gamma * abs(slack)))
    
    def get_risk_threshold(self, risk_tolerance: float = 0.1) -> float:
        """
        计算给定风险容忍度下的松弛时间阈值
        
        当惩罚梯度超过风险容忍度时的临界松弛时间
        
        Args:
            risk_tolerance: 可接受的惩罚梯度
            
        Returns:
            临界松弛时间 (负值)
        """
        # βγ * exp(γ*|s|) = risk_tolerance
        # |s| = ln(risk_tolerance / (βγ)) / γ
        if risk_tolerance <= 0:
            return float('-inf')
        
        ratio = risk_tolerance / (self.config.beta * self.config.gamma)
        if ratio <= 0:
            return float('-inf')
        
        return -np.log(ratio) / self.config.gamma
    
    def sensitivity_analysis(
        self,
        param_name: str,
        param_range: np.ndarray,
        test_slacks: np.ndarray = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        参数敏感性分析
        
        Args:
            param_name: 参数名 ('beta', 'gamma', 'lambda_slack', 'eta')
            param_range: 参数取值范围
            test_slacks: 测试用松弛时间数组
            
        Returns:
            (参数值数组, 对应的平均奖励数组)
        """
        if test_slacks is None:
            test_slacks = np.linspace(-50, 100, 100)
        
        avg_rewards = []
        
        for param_val in param_range:
            # 创建临时配置
            temp_config = BarrierRewardConfig(
                r_goodput=self.config.r_goodput,
                lambda_slack=self.config.lambda_slack,
                eta=self.config.eta,
                beta=self.config.beta,
                gamma=self.config.gamma,
                r_min=self.config.r_min
            )
            
            # 修改指定参数
            setattr(temp_config, param_name, param_val)
            
            # 计算奖励
            rewards = []
            for slack in test_slacks:
                latency = 100.0  # 固定latency
                deadline = 100.0 + slack
                r = calculate_barrier_reward(latency, deadline, temp_config)
                rewards.append(r)
            
            avg_rewards.append(np.mean(rewards))
        
        return param_range, np.array(avg_rewards)
    
    def reset_stats(self):
        """重置统计信息"""
        self.total_calls = 0
        self.success_count = 0
        self.violation_count = 0
        self.total_reward = 0.0
    
    @property
    def success_rate(self) -> float:
        """成功率"""
        if self.total_calls == 0:
            return 0.0
        return self.success_count / self.total_calls
    
    @property
    def average_reward(self) -> float:
        """平均奖励"""
        if self.total_calls == 0:
            return 0.0
        return self.total_reward / self.total_calls
    
    def __repr__(self) -> str:
        return (f"BarrierRewardFunction(β={self.config.beta}, "
                f"γ={self.config.gamma}, "
                f"success_rate={self.success_rate:.2%})")


# 预定义配置
class RewardConfigs:
    """预定义的奖励函数配置"""
    
    # 保守配置: 高惩罚，对违约零容忍
    CONSERVATIVE = BarrierRewardConfig(
        beta=100.0,
        gamma=1.0,
        lambda_slack=0.05,
        eta=0.05
    )
    
    # 平衡配置: 默认参数
    BALANCED = BarrierRewardConfig()
    
    # 激进配置: 允许少量违约以换取更高吞吐
    AGGRESSIVE = BarrierRewardConfig(
        beta=5.0,
        gamma=0.3,
        lambda_slack=0.2,
        eta=0.2
    )
    
    # 微秒级配置: 针对微秒级任务优化
    MICROSECOND = BarrierRewardConfig(
        beta=50.0,
        gamma=2.0,  # 更陡峭的惩罚曲线
        lambda_slack=0.1,
        eta=0.5,  # 对短松弛时间更敏感
        max_slack_bonus=100.0  # 微秒级
    )
