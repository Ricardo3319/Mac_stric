"""
Original Malcolm: 原版Malcolm复现

复现SIGMETRICS '22论文中的Malcolm算法核心机制:
- 多智能体强化学习 (MARL)
- 方差最小化目标函数
- Actor-Critic架构
- Consensus更新

这是用于对比实验的基线实现。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
import time

from .base import LoadBalancer, GlobalState

import sys
sys.path.append('..')
from ..core.task import Task
from ..rl.replay_buffer import ReplayBuffer


@dataclass
class MalcolmConfig:
    """原版Malcolm配置"""
    
    num_nodes: int = 16
    hidden_dim: int = 128
    learning_rate: float = 1e-4
    gamma: float = 0.99
    
    # 方差惩罚系数
    variance_penalty: float = 1.0
    
    # 迁移成本
    migration_cost: float = 0.1
    
    # Consensus更新间隔
    consensus_interval: int = 100
    
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class MalcolmActorCritic(nn.Module):
    """
    Malcolm的Actor-Critic网络
    
    Actor: 输出调度概率分布
    Critic: 估计状态价值 (负方差)
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        # 共享特征提取
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Actor头
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Critic头
        self.critic = nn.Linear(hidden_dim, 1)
    
    def forward(self, state: torch.Tensor):
        """
        前向传播
        
        Returns:
            (action_probs, state_value)
        """
        features = self.shared(state)
        action_probs = self.actor(features)
        state_value = self.critic(features)
        return action_probs, state_value
    
    def get_action(self, state: torch.Tensor) -> torch.Tensor:
        """获取动作概率"""
        features = self.shared(state)
        return self.actor(features)
    
    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        """获取状态价值"""
        features = self.shared(state)
        return self.critic(features)


class MalcolmOriginalBalancer(LoadBalancer):
    """
    原版Malcolm负载均衡器
    
    核心机制:
    1. 目标函数: -Σ(xi - xj)² - C(a) (最小化负载方差)
    2. 状态: 负载向量 [x1, x2, ..., xn]
    3. 动作: 调度到节点i
    4. Actor-Critic + Consensus
    """
    
    def __init__(
        self,
        num_nodes: int,
        config: Optional[MalcolmConfig] = None,
        **kwargs
    ):
        """
        初始化原版Malcolm
        
        Args:
            num_nodes: 节点数量
            config: Malcolm配置
        """
        super().__init__(num_nodes, **kwargs)
        self.name = "Malcolm-Original"
        self.config = config or MalcolmConfig(num_nodes=num_nodes)
        self.device = torch.device(self.config.device)
        
        # 状态维度 = 节点数 (负载向量)
        self.state_dim = num_nodes
        self.action_dim = num_nodes
        
        # Actor-Critic网络
        self.network = MalcolmActorCritic(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=self.config.hidden_dim
        ).to(self.device)
        
        self.optimizer = optim.Adam(
            self.network.parameters(),
            lr=self.config.learning_rate
        )
        
        # 经验回放
        self.replay_buffer = ReplayBuffer(capacity=10000)
        
        # 训练状态
        self.training_steps = 0
        self.last_state = None
        self.last_action = None
        
        # 用于探索
        self.epsilon = 0.1
    
    def _get_state_from_global(self, global_state: GlobalState) -> np.ndarray:
        """
        从全局状态提取Malcolm状态 (负载向量)
        
        注意: 这里只使用队列长度/负载因子，
        不使用截止时间信息 (这是Malcolm的关键限制)
        """
        return global_state.get_load_factors()
    
    def schedule(self, task: Task, global_state: GlobalState) -> int:
        """
        基于方差最小化的调度决策
        
        Args:
            task: 待调度任务
            global_state: 全局状态
            
        Returns:
            目标节点ID
        """
        start_time = time.perf_counter()
        
        # 提取状态
        state = self._get_state_from_global(global_state)
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # ε-贪婪策略
        if self.rng.random() < self.epsilon:
            action = self.rng.randint(self.num_nodes)
        else:
            with torch.no_grad():
                action_probs = self.network.get_action(state_tensor)
                action = torch.argmax(action_probs, dim=1).item()
        
        # 记录用于训练
        self.last_state = state
        self.last_action = action
        
        # 统计
        decision_time = (time.perf_counter() - start_time) * 1e6
        self.decision_times.append(decision_time)
        self.total_decisions += 1
        
        return int(action)
    
    def calculate_reward(
        self,
        load_vector: np.ndarray,
        action: int,
        prev_load_vector: Optional[np.ndarray] = None
    ) -> float:
        """
        计算Malcolm奖励 (方差惩罚)
        
        u(x, a) = -Σ(xi - xj)² - C(a)
        
        Args:
            load_vector: 当前负载向量
            action: 执行的动作
            prev_load_vector: 之前的负载向量
            
        Returns:
            奖励值
        """
        # 计算负载方差
        mean_load = np.mean(load_vector)
        variance = np.sum((load_vector - mean_load) ** 2)
        
        # 方差惩罚
        variance_penalty = -self.config.variance_penalty * variance
        
        # 迁移成本 (如果发生了任务迁移)
        migration_penalty = -self.config.migration_cost
        
        return variance_penalty + migration_penalty
    
    def update_policy(
        self,
        rewards: List[float],
        next_state: GlobalState
    ):
        """
        更新Actor-Critic策略
        
        Args:
            rewards: 奖励列表
            next_state: 下一状态
        """
        if self.last_state is None or self.last_action is None:
            return
        
        # 提取下一状态
        next_state_arr = self._get_state_from_global(next_state)
        
        # 计算奖励
        reward = self.calculate_reward(next_state_arr, self.last_action)
        
        # 存储转移
        self.replay_buffer.push(
            self.last_state,
            self.last_action,
            reward,
            next_state_arr,
            False
        )
        
        # 训练
        if self.replay_buffer.is_ready(64):
            self._train_step()
        
        self.training_steps += 1
        
        # Consensus更新
        if self.training_steps % self.config.consensus_interval == 0:
            self._consensus_update()
    
    def _train_step(self):
        """执行一步训练"""
        # 采样批次
        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(64)
        
        # 转换为张量
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # 计算目标值
        with torch.no_grad():
            next_values = self.network.get_value(next_states).squeeze()
            targets = rewards + self.config.gamma * (1 - dones) * next_values
        
        # 当前值
        action_probs, values = self.network(states)
        values = values.squeeze()
        
        # Critic损失 (MSE)
        critic_loss = F.mse_loss(values, targets)
        
        # Actor损失 (Policy Gradient)
        advantage = (targets - values).detach()
        log_probs = torch.log(action_probs.gather(1, actions.unsqueeze(1)) + 1e-8)
        actor_loss = -(log_probs.squeeze() * advantage).mean()
        
        # 总损失
        loss = actor_loss + 0.5 * critic_loss
        
        # 更新
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        self.optimizer.step()
    
    def _consensus_update(self):
        """
        Consensus更新 (多智能体同步)
        
        在实际MARL中，各节点会交换参数并取平均。
        这里简化为周期性地降低学习率。
        """
        # 简化实现：略微降低学习率以模拟consensus收敛
        for param_group in self.optimizer.param_groups:
            param_group['lr'] *= 0.999
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'network': self.network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'training_steps': self.training_steps
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.training_steps = checkpoint['training_steps']
    
    def reset(self):
        """重置状态"""
        super().reset()
        self.last_state = None
        self.last_action = None


class MalcolmStrictBalancer(LoadBalancer):
    """
    Malcolm-Strict负载均衡器
    
    与原版Malcolm的关键区别:
    1. 状态: 松弛时间直方图 (而非负载向量)
    2. 奖励: 障碍函数 (而非方差惩罚)
    3. 算法: IQN分布RL (而非普通AC)
    4. 决策: CVaR风险感知 (而非期望最大化)
    """
    
    def __init__(
        self,
        num_nodes: int,
        iqn_agent = None,  # IQNAgent实例
        **kwargs
    ):
        """
        初始化Malcolm-Strict
        
        Args:
            num_nodes: 节点数量
            iqn_agent: IQN智能体实例
        """
        super().__init__(num_nodes, **kwargs)
        self.name = "Malcolm-Strict"
        self.iqn_agent = iqn_agent
        
        # 如果没有提供agent，延迟初始化
        if self.iqn_agent is None:
            from ..rl.iqn_agent import IQNAgent, IQNConfig
            config = IQNConfig(
                state_dim=num_nodes * 7 + 19,  # GST + 本地STH
                action_dim=num_nodes
            )
            self.iqn_agent = IQNAgent(config)
    
    def schedule(self, task: Task, global_state: GlobalState) -> int:
        """
        基于CVaR风险的调度决策
        """
        # 构建状态 (这里简化为使用全局状态)
        state = self._construct_state(global_state)
        
        # 使用IQN选择动作
        action = self.iqn_agent.select_action(
            state,
            epsilon=0.1,
            risk_averse=True
        )
        
        self.total_decisions += 1
        return int(action)
    
    def _construct_state(self, global_state: GlobalState) -> np.ndarray:
        """构建IQN输入状态"""
        # 简化实现：使用节点特征矩阵
        features = []
        for payload in global_state.node_payloads:
            features.extend([
                payload.load_ratio,
                payload.slack_p10 / 100.0,
                payload.slack_p50 / 100.0,
                payload.queue_len / 100.0,
                float(payload.is_panic),
                float(payload.is_idle),
                float(payload.is_overload),
            ])
        
        # 添加聚合统计
        loads = global_state.get_load_factors()
        features.extend([
            np.mean(loads),
            np.std(loads),
            np.max(loads),
        ])
        
        return np.array(features, dtype=np.float32)
