"""
IQN Agent: 隐式分位数网络智能体

核心特点:
- 分布强化学习：建模回报的完整分布，而非仅仅期望值
- 风险感知决策：基于CVaR选择动作，规避尾部风险
- 分位数回归：使用非对称Huber损失训练

参考:
- Dabney et al., "Implicit Quantile Networks for Distributional RL", ICML 2018
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Optional, Tuple, List
from dataclasses import dataclass
import math

from .replay_buffer import ReplayBuffer, PrioritizedReplayBuffer


@dataclass
class IQNConfig:
    """IQN配置"""
    
    # 网络结构
    state_dim: int = 19  # STH(16) + stats(3)
    action_dim: int = 16  # 目标节点数
    hidden_dim: int = 256
    num_layers: int = 3
    embedding_dim: int = 64  # 分位数嵌入维度
    
    # 分位数采样
    num_quantiles: int = 32  # 训练时采样的分位数数量
    num_quantiles_policy: int = 32  # 策略评估时的分位数数量
    
    # 训练参数
    learning_rate: float = 1e-4
    gamma: float = 0.99
    tau: float = 0.005  # 软更新系数
    batch_size: int = 256
    
    # 风险参数
    risk_alpha: float = 0.1  # CVaR分位点 (0.1 = 关注最差10%情况)
    
    # Huber损失参数
    kappa: float = 1.0
    
    # 设备
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class CosineEmbedding(nn.Module):
    """
    余弦分位数嵌入
    
    将分位数τ ∈ [0,1] 嵌入到高维空间
    cos(πiτ) for i = 1, ..., n
    """
    
    def __init__(self, num_cosines: int = 64, embedding_dim: int = 64):
        """
        初始化余弦嵌入
        
        Args:
            num_cosines: 余弦基数量
            embedding_dim: 输出嵌入维度
        """
        super().__init__()
        self.num_cosines = num_cosines
        
        # 频率: π * [1, 2, ..., n]
        self.register_buffer(
            'frequencies',
            torch.arange(1, num_cosines + 1, dtype=torch.float32) * math.pi
        )
        
        # 投影层
        self.fc = nn.Linear(num_cosines, embedding_dim)
    
    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        """
        计算分位数嵌入
        
        Args:
            tau: 分位数张量 (batch_size, num_quantiles)
            
        Returns:
            嵌入张量 (batch_size, num_quantiles, embedding_dim)
        """
        # (batch, num_q, 1) * (num_cosines,) -> (batch, num_q, num_cosines)
        cos_features = torch.cos(tau.unsqueeze(-1) * self.frequencies)
        
        # (batch, num_q, embedding_dim)
        embedding = F.relu(self.fc(cos_features))
        
        return embedding


class IQNNetwork(nn.Module):
    """
    隐式分位数网络 (IQN)
    
    架构:
    1. 状态编码器: 将状态映射到特征空间
    2. 分位数嵌入: 将τ映射到嵌入空间
    3. 融合网络: 结合状态特征和分位数嵌入，输出分位数值
    """
    
    def __init__(self, config: IQNConfig):
        """
        初始化IQN网络
        
        Args:
            config: 网络配置
        """
        super().__init__()
        self.config = config
        
        # 状态编码器
        layers = []
        input_dim = config.state_dim
        for i in range(config.num_layers - 1):
            layers.extend([
                nn.Linear(input_dim, config.hidden_dim),
                nn.ReLU(),
            ])
            input_dim = config.hidden_dim
        
        self.state_encoder = nn.Sequential(*layers)
        
        # 分位数嵌入
        self.tau_embedding = CosineEmbedding(
            num_cosines=config.embedding_dim,
            embedding_dim=config.hidden_dim
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.action_dim)
        )
    
    def forward(
        self,
        state: torch.Tensor,
        tau: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            state: 状态张量 (batch_size, state_dim)
            tau: 分位数张量 (batch_size, num_quantiles)
            
        Returns:
            分位数值 (batch_size, num_quantiles, action_dim)
        """
        batch_size = state.shape[0]
        num_quantiles = tau.shape[1]
        
        # 状态编码 (batch, hidden_dim)
        state_features = self.state_encoder(state)
        
        # 分位数嵌入 (batch, num_q, hidden_dim)
        tau_features = self.tau_embedding(tau)
        
        # 融合: 状态特征 * 分位数嵌入 (逐元素相乘)
        # (batch, 1, hidden_dim) * (batch, num_q, hidden_dim)
        state_features = state_features.unsqueeze(1)
        fused = state_features * tau_features
        
        # 输出分位数值 (batch, num_q, action_dim)
        quantile_values = self.fusion(fused)
        
        return quantile_values
    
    def get_quantile_values(
        self,
        state: torch.Tensor,
        num_quantiles: int = 32
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取分位数值（采样τ）
        
        Args:
            state: 状态张量
            num_quantiles: 采样数量
            
        Returns:
            (分位数τ, 分位数值)
        """
        batch_size = state.shape[0]
        
        # 均匀采样τ
        tau = torch.rand(batch_size, num_quantiles, device=state.device)
        
        quantile_values = self.forward(state, tau)
        
        return tau, quantile_values


class IQNAgent:
    """
    IQN智能体
    
    功能:
    - 基于分布RL的动作选择
    - CVaR风险感知策略
    - 分位数回归训练
    """
    
    def __init__(
        self,
        config: Optional[IQNConfig] = None,
        use_prioritized_replay: bool = True
    ):
        """
        初始化IQN智能体
        
        Args:
            config: 智能体配置
            use_prioritized_replay: 是否使用优先级经验回放
        """
        self.config = config or IQNConfig()
        self.device = torch.device(self.config.device)
        
        # 网络
        self.policy_net = IQNNetwork(self.config).to(self.device)
        self.target_net = IQNNetwork(self.config).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # 优化器
        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=self.config.learning_rate
        )
        
        # 经验回放
        if use_prioritized_replay:
            self.replay_buffer = PrioritizedReplayBuffer(
                capacity=100000,
                alpha=0.6,
                beta=0.4
            )
        else:
            self.replay_buffer = ReplayBuffer(capacity=100000)
        
        self.use_per = use_prioritized_replay
        
        # 训练统计
        self.training_steps = 0
        self.losses = []
        self._last_q_value = 0.0
    
    def get_q_value(self) -> float:
        """获取最近的Q值估计"""
        return self._last_q_value
    
    def select_action(
        self,
        state: np.ndarray,
        epsilon: float = 0.0,
        risk_averse: bool = True
    ) -> int:
        """
        选择动作
        
        Args:
            state: 状态
            epsilon: 探索率
            risk_averse: 是否使用风险厌恶策略 (CVaR)
            
        Returns:
            动作索引
        """
        # ε-贪婪探索
        if np.random.random() < epsilon:
            return np.random.randint(self.config.action_dim)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            # 获取分位数值
            tau, quantile_values = self.policy_net.get_quantile_values(
                state_tensor,
                self.config.num_quantiles_policy
            )
            
            if risk_averse:
                # CVaR策略: 只考虑最差α比例的分位数
                alpha = self.config.risk_alpha
                k = max(1, int(alpha * self.config.num_quantiles_policy))
                
                # 对每个动作，取最小k个分位数的均值
                # quantile_values: (1, num_q, action_dim)
                sorted_values, _ = torch.sort(quantile_values, dim=1)
                cvar_values = sorted_values[:, :k, :].mean(dim=1)  # (1, action_dim)
                
                action = cvar_values.argmax(dim=1).item()
            else:
                # 期望值策略
                q_values = quantile_values.mean(dim=1)  # (1, action_dim)
                action = q_values.argmax(dim=1).item()
        
        return action
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """存储转移到经验回放"""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train_step(self) -> Optional[float]:
        """
        执行一步训练
        
        Returns:
            损失值，如果样本不足则返回None
        """
        if not self.replay_buffer.is_ready(self.config.batch_size):
            return None
        
        # 采样批次
        if self.use_per:
            (states, actions, rewards, next_states, dones,
             indices, weights) = self.replay_buffer.sample(self.config.batch_size)
            weights = torch.FloatTensor(weights).to(self.device)
        else:
            states, actions, rewards, next_states, dones = \
                self.replay_buffer.sample(self.config.batch_size)
            weights = torch.ones(self.config.batch_size).to(self.device)
        
        # 转换为张量
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        batch_size = states.shape[0]
        
        # 当前Q值分布
        tau, current_quantiles = self.policy_net.get_quantile_values(
            states, self.config.num_quantiles
        )
        # 选择执行的动作对应的分位数
        # current_quantiles: (batch, num_q, action_dim)
        actions_expanded = actions.unsqueeze(1).unsqueeze(2).expand(
            -1, self.config.num_quantiles, 1
        )
        current_quantiles = current_quantiles.gather(2, actions_expanded).squeeze(2)
        # (batch, num_q)
        
        # 目标Q值分布
        with torch.no_grad():
            # 使用目标网络计算下一状态的分位数
            tau_next, next_quantiles = self.target_net.get_quantile_values(
                next_states, self.config.num_quantiles
            )
            
            # 贪婪选择动作 (基于期望值)
            next_q_values = next_quantiles.mean(dim=1)  # (batch, action_dim)
            next_actions = next_q_values.argmax(dim=1)  # (batch,)
            
            # 获取选中动作的分位数
            next_actions_expanded = next_actions.unsqueeze(1).unsqueeze(2).expand(
                -1, self.config.num_quantiles, 1
            )
            next_quantiles = next_quantiles.gather(2, next_actions_expanded).squeeze(2)
            # (batch, num_q)
            
            # TD目标
            target_quantiles = rewards.unsqueeze(1) + \
                self.config.gamma * (1 - dones.unsqueeze(1)) * next_quantiles
        
        # 分位数回归损失
        loss = self._quantile_huber_loss(
            current_quantiles, target_quantiles, tau, weights
        )
        
        # 优化
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()
        
        # 更新优先级
        if self.use_per:
            td_errors = (current_quantiles.mean(dim=1) - 
                        target_quantiles.mean(dim=1)).abs().detach().cpu().numpy()
            self.replay_buffer.update_priorities(indices, td_errors)
        
        # 软更新目标网络
        self._soft_update()
        
        self.training_steps += 1
        self.losses.append(loss.item())
        
        return loss.item()
    
    def _quantile_huber_loss(
        self,
        current: torch.Tensor,
        target: torch.Tensor,
        tau: torch.Tensor,
        weights: torch.Tensor
    ) -> torch.Tensor:
        """
        计算分位数Huber损失
        
        非对称Huber损失:
        ρ_τ^κ(u) = |τ - I(u < 0)| * L_κ(u) / κ
        
        Args:
            current: 当前分位数估计 (batch, num_q)
            target: 目标分位数 (batch, num_q)
            tau: 分位数值 (batch, num_q)
            weights: 样本权重 (batch,)
            
        Returns:
            损失值
        """
        batch_size = current.shape[0]
        num_quantiles = current.shape[1]
        num_target_quantiles = target.shape[1]
        
        # 扩展维度以计算所有配对
        # current: (batch, num_q, 1)
        # target: (batch, 1, num_target_q)
        current = current.unsqueeze(2)
        target = target.unsqueeze(1)
        
        # TD误差 (batch, num_q, num_target_q)
        td_error = target - current
        
        # Huber损失
        huber_loss = torch.where(
            td_error.abs() <= self.config.kappa,
            0.5 * td_error.pow(2),
            self.config.kappa * (td_error.abs() - 0.5 * self.config.kappa)
        )
        
        # 分位数权重
        # tau: (batch, num_q, 1)
        tau = tau.unsqueeze(2)
        quantile_weight = torch.abs(tau - (td_error < 0).float())
        
        # 加权损失
        loss = quantile_weight * huber_loss / self.config.kappa
        
        # 平均
        loss = loss.mean(dim=2).mean(dim=1)  # (batch,)
        
        # 应用样本权重
        loss = (loss * weights).mean()
        
        return loss
    
    def update_target(self):
        """更新目标网络（公共接口）"""
        self._soft_update()
    
    def _soft_update(self):
        """软更新目标网络"""
        for target_param, policy_param in zip(
            self.target_net.parameters(),
            self.policy_net.parameters()
        ):
            target_param.data.copy_(
                self.config.tau * policy_param.data +
                (1 - self.config.tau) * target_param.data
            )
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'training_steps': self.training_steps,
            'config': self.config
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.training_steps = checkpoint['training_steps']
    
    def get_value_distribution(
        self,
        state: np.ndarray,
        action: int,
        num_samples: int = 100
    ) -> np.ndarray:
        """
        获取指定状态-动作对的值分布
        
        用于可视化和分析
        
        Args:
            state: 状态
            action: 动作
            num_samples: 采样数量
            
        Returns:
            分位数值数组
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            # 均匀采样τ
            tau = torch.linspace(0.01, 0.99, num_samples).unsqueeze(0).to(self.device)
            
            quantile_values = self.policy_net.forward(state_tensor, tau)
            
            # 选择动作
            values = quantile_values[0, :, action].cpu().numpy()
        
        return values
    
    def compute_cvar(
        self,
        state: np.ndarray,
        action: int,
        alpha: float = 0.1
    ) -> float:
        """
        计算CVaR (条件风险价值)
        
        CVaR_α = E[Z | Z <= VaR_α]
        即最差α比例情况下的期望回报
        
        Args:
            state: 状态
            action: 动作
            alpha: 风险分位点
            
        Returns:
            CVaR值
        """
        values = self.get_value_distribution(state, action, num_samples=100)
        k = max(1, int(alpha * len(values)))
        sorted_values = np.sort(values)
        return sorted_values[:k].mean()
