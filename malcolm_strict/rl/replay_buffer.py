"""
Replay Buffer: 经验回放缓冲区

支持:
- 标准均匀采样回放
- 优先级经验回放 (PER)
- N步回报计算
"""

import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Tuple, Optional, List, Dict, Any
import random


@dataclass
class Transition:
    """单步转移"""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    
    # 额外信息
    info: Optional[Dict[str, Any]] = None


class ReplayBuffer:
    """
    标准经验回放缓冲区
    
    使用均匀随机采样
    """
    
    def __init__(self, capacity: int = 100000):
        """
        初始化回放缓冲区
        
        Args:
            capacity: 缓冲区容量
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None
    ):
        """
        添加转移到缓冲区
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一状态
            done: 是否终止
            info: 额外信息
        """
        transition = Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            info=info
        )
        self.buffer.append(transition)
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        均匀随机采样批次
        
        Args:
            batch_size: 批次大小
            
        Returns:
            (states, actions, rewards, next_states, dones)
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        transitions = random.sample(list(self.buffer), batch_size)
        
        states = np.stack([t.state for t in transitions])
        actions = np.array([t.action for t in transitions], dtype=np.int64)
        rewards = np.array([t.reward for t in transitions], dtype=np.float32)
        next_states = np.stack([t.next_state for t in transitions])
        dones = np.array([t.done for t in transitions], dtype=np.float32)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def is_ready(self, batch_size: int) -> bool:
        """检查是否有足够的样本进行采样"""
        return len(self.buffer) >= batch_size
    
    def clear(self):
        """清空缓冲区"""
        self.buffer.clear()


class SumTree:
    """
    Sum Tree数据结构
    
    用于优先级经验回放的高效采样
    支持O(log n)的更新和采样
    """
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write_idx = 0
        self.n_entries = 0
    
    def _propagate(self, idx: int, change: float):
        """向上传播优先级变化"""
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)
    
    def _retrieve(self, idx: int, s: float) -> int:
        """根据优先级值检索叶节点"""
        left = 2 * idx + 1
        right = left + 1
        
        if left >= len(self.tree):
            return idx
        
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])
    
    def total(self) -> float:
        """返回总优先级"""
        return self.tree[0]
    
    def add(self, priority: float, data):
        """添加数据和优先级"""
        idx = self.write_idx + self.capacity - 1
        
        self.data[self.write_idx] = data
        self.update(idx, priority)
        
        self.write_idx = (self.write_idx + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)
    
    def update(self, idx: int, priority: float):
        """更新优先级"""
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)
    
    def get(self, s: float) -> Tuple[int, float, Any]:
        """根据优先级值获取数据"""
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]


class PrioritizedReplayBuffer:
    """
    优先级经验回放缓冲区 (PER)
    
    基于TD误差的优先级采样，让重要的转移被更频繁地学习
    
    参考: Schaul et al., "Prioritized Experience Replay", ICLR 2016
    """
    
    # 小常数，防止优先级为0
    EPSILON = 0.01
    
    def __init__(
        self,
        capacity: int = 100000,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001
    ):
        """
        初始化优先级回放缓冲区
        
        Args:
            capacity: 缓冲区容量
            alpha: 优先级指数 (0=均匀, 1=完全按优先级)
            beta: 重要性采样权重 (初始值)
            beta_increment: beta每步增量 (趋向1)
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        
        self.tree = SumTree(capacity)
        self.max_priority = 1.0
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None
    ):
        """
        添加转移到缓冲区
        
        新样本使用最大优先级，确保至少被采样一次
        """
        transition = Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            info=info
        )
        
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, transition)
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        优先级采样
        
        Args:
            batch_size: 批次大小
            
        Returns:
            (states, actions, rewards, next_states, dones, indices, weights)
        """
        n_entries = self.tree.n_entries
        if n_entries < batch_size:
            batch_size = n_entries
        
        indices = []
        priorities = []
        transitions = []
        
        # 分段采样
        segment = self.tree.total() / batch_size
        
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            
            idx, priority, data = self.tree.get(s)
            indices.append(idx)
            priorities.append(priority)
            transitions.append(data)
        
        # 计算重要性采样权重
        sampling_probs = np.array(priorities) / self.tree.total()
        weights = (n_entries * sampling_probs) ** (-self.beta)
        weights = weights / weights.max()  # 归一化
        
        # 更新beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        # 打包数据
        states = np.stack([t.state for t in transitions])
        actions = np.array([t.action for t in transitions], dtype=np.int64)
        rewards = np.array([t.reward for t in transitions], dtype=np.float32)
        next_states = np.stack([t.next_state for t in transitions])
        dones = np.array([t.done for t in transitions], dtype=np.float32)
        
        return (states, actions, rewards, next_states, dones, 
                np.array(indices), weights.astype(np.float32))
    
    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """
        更新样本优先级
        
        Args:
            indices: 样本索引
            td_errors: TD误差绝对值
        """
        priorities = (np.abs(td_errors) + self.EPSILON) ** self.alpha
        
        for idx, priority in zip(indices, priorities):
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self) -> int:
        return self.tree.n_entries
    
    def is_ready(self, batch_size: int) -> bool:
        return self.tree.n_entries >= batch_size


class NStepReplayBuffer:
    """
    N步回报经验回放
    
    计算N步TD目标，减少偏差
    """
    
    def __init__(
        self,
        capacity: int = 100000,
        n_step: int = 3,
        gamma: float = 0.99
    ):
        """
        初始化N步回放缓冲区
        
        Args:
            capacity: 缓冲区容量
            n_step: 步数
            gamma: 折扣因子
        """
        self.capacity = capacity
        self.n_step = n_step
        self.gamma = gamma
        
        self.buffer = ReplayBuffer(capacity)
        self.n_step_buffer = deque(maxlen=n_step)
    
    def _get_n_step_info(self) -> Tuple[float, np.ndarray, bool]:
        """计算N步回报和终止状态"""
        reward, next_state, done = self.n_step_buffer[-1][2:5]
        
        for transition in reversed(list(self.n_step_buffer)[:-1]):
            r, n_s, d = transition[2:5]
            reward = r + self.gamma * reward * (1 - d)
            next_state, done = (n_s, d) if d else (next_state, done)
        
        return reward, next_state, done
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None
    ):
        """添加转移"""
        self.n_step_buffer.append((state, action, reward, next_state, done, info))
        
        # 缓冲区满后开始计算N步回报
        if len(self.n_step_buffer) == self.n_step:
            n_step_reward, n_step_next_state, n_step_done = self._get_n_step_info()
            state, action = self.n_step_buffer[0][:2]
            
            self.buffer.push(
                state, action, n_step_reward,
                n_step_next_state, n_step_done, info
            )
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """采样"""
        return self.buffer.sample(batch_size)
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def is_ready(self, batch_size: int) -> bool:
        return self.buffer.is_ready(batch_size)
