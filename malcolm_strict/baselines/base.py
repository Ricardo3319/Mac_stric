"""
Load Balancer Base Class: 负载均衡器基类

所有调度算法的抽象基类，定义统一接口。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import numpy as np

import sys
sys.path.append('..')
from ..core.task import Task
from ..core.heartbeat import HeartbeatPayload


@dataclass
class GlobalState:
    """
    全局状态视图
    
    调度器可见的全局信息
    """
    
    # 各节点状态
    node_payloads: List[HeartbeatPayload] = field(default_factory=list)
    
    # 时间戳
    timestamp: float = 0.0
    
    # 状态陈旧度 (每个节点)
    staleness: Optional[np.ndarray] = None
    
    @property
    def num_nodes(self) -> int:
        return len(self.node_payloads)
    
    def get_queue_lengths(self) -> np.ndarray:
        """获取各节点队列长度"""
        return np.array([p.queue_len for p in self.node_payloads])
    
    def get_load_factors(self) -> np.ndarray:
        """获取各节点负载因子"""
        return np.array([p.load_ratio for p in self.node_payloads])
    
    def get_slack_p10(self) -> np.ndarray:
        """获取各节点的P10松弛时间"""
        return np.array([p.slack_p10 for p in self.node_payloads])
    
    def get_idle_nodes(self) -> List[int]:
        """获取空闲节点列表"""
        return [i for i, p in enumerate(self.node_payloads) if p.is_idle]
    
    def get_non_panic_nodes(self) -> List[int]:
        """获取非PANIC节点列表"""
        return [i for i, p in enumerate(self.node_payloads) if not p.is_panic]


class LoadBalancer(ABC):
    """
    负载均衡器抽象基类
    
    所有调度算法必须实现:
    - schedule(): 为任务选择目标节点
    - update_policy(): 更新策略 (仅RL算法需要)
    """
    
    def __init__(self, num_nodes: int, **kwargs):
        """
        初始化负载均衡器
        
        Args:
            num_nodes: 节点数量
            **kwargs: 额外参数
        """
        self.num_nodes = num_nodes
        self.rng = np.random.RandomState(kwargs.get('seed', 42))
        
        # 统计
        self.total_decisions = 0
        self.decision_times: List[float] = []
    
    @abstractmethod
    def schedule(self, task: Task, global_state: GlobalState) -> int:
        """
        为任务选择目标节点
        
        Args:
            task: 待调度任务
            global_state: 全局状态视图
            
        Returns:
            目标节点ID
        """
        pass
    
    def update_policy(
        self,
        rewards: List[float],
        next_state: GlobalState
    ):
        """
        更新策略 (仅RL算法需要实现)
        
        Args:
            rewards: 奖励列表
            next_state: 下一状态
        """
        pass
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'total_decisions': self.total_decisions,
            'mean_decision_time': np.mean(self.decision_times) if self.decision_times else 0,
        }
    
    def reset(self):
        """重置状态"""
        self.total_decisions = 0
        self.decision_times.clear()


class OracleBalancer(LoadBalancer):
    """
    Oracle调度器 (理想情况，用于理论对比)
    
    假设有完美的全局知识，选择能最小化完成时间的节点。
    这是一个上界参考，实际中不可实现。
    """
    
    def __init__(self, num_nodes: int, **kwargs):
        super().__init__(num_nodes, **kwargs)
        self.name = "Oracle"
    
    def schedule(self, task: Task, global_state: GlobalState) -> int:
        """
        完美调度: 选择使完成时间最小的节点
        """
        best_node = 0
        best_completion_time = float('inf')
        
        for i, payload in enumerate(global_state.node_payloads):
            # 预估完成时间 = 等待时间 + 服务时间
            # 假设处理速度已编码在load_factor中
            estimated_wait = payload.queue_len * 10.0  # 简化估算
            completion_time = estimated_wait + task.service_time_est
            
            if completion_time < best_completion_time:
                best_completion_time = completion_time
                best_node = i
        
        self.total_decisions += 1
        return best_node
