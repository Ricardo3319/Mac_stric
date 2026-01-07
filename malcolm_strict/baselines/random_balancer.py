"""
Random Balancer: 随机负载均衡器

最简单的基线，用于对比其他算法的改进程度。
"""

import numpy as np
import time

from .base import LoadBalancer, GlobalState

import sys
sys.path.append('..')
from ..core.task import Task


class RandomBalancer(LoadBalancer):
    """
    随机负载均衡器
    
    均匀随机选择目标节点，不考虑任何状态信息。
    这是最简单的基线。
    """
    
    def __init__(self, num_nodes: int, **kwargs):
        """
        初始化随机均衡器
        
        Args:
            num_nodes: 节点数量
        """
        super().__init__(num_nodes, **kwargs)
        self.name = "Random"
    
    def schedule(self, task: Task, global_state: GlobalState) -> int:
        """
        随机选择节点
        
        Args:
            task: 待调度任务
            global_state: 全局状态 (忽略)
            
        Returns:
            随机选择的节点ID
        """
        target = self.rng.randint(self.num_nodes)
        self.total_decisions += 1
        return int(target)


class RoundRobinBalancer(LoadBalancer):
    """
    轮询负载均衡器
    
    按顺序循环分配任务到各节点。
    简单但不考虑负载差异。
    """
    
    def __init__(self, num_nodes: int, **kwargs):
        """
        初始化轮询均衡器
        
        Args:
            num_nodes: 节点数量
        """
        super().__init__(num_nodes, **kwargs)
        self.name = "RoundRobin"
        self.current_node = 0
    
    def schedule(self, task: Task, global_state: GlobalState) -> int:
        """
        轮询选择节点
        """
        target = self.current_node
        self.current_node = (self.current_node + 1) % self.num_nodes
        self.total_decisions += 1
        return target
    
    def reset(self):
        """重置状态"""
        super().reset()
        self.current_node = 0


class LocalityAwareBalancer(LoadBalancer):
    """
    局部性感知负载均衡器
    
    考虑任务来源，优先分配到本地节点，减少网络开销。
    """
    
    def __init__(
        self,
        num_nodes: int,
        local_preference: float = 0.7,
        **kwargs
    ):
        """
        初始化局部性感知均衡器
        
        Args:
            num_nodes: 节点数量
            local_preference: 本地偏好概率
        """
        super().__init__(num_nodes, **kwargs)
        self.name = "LocalityAware"
        self.local_preference = local_preference
    
    def schedule(self, task: Task, global_state: GlobalState) -> int:
        """
        优先本地调度
        """
        # 如果任务有源节点信息
        if task.source_node is not None:
            if self.rng.random() < self.local_preference:
                # 检查本地节点是否过载
                local_payload = global_state.node_payloads[task.source_node]
                if not local_payload.is_overload:
                    self.total_decisions += 1
                    return task.source_node
        
        # 否则随机选择
        target = self.rng.randint(self.num_nodes)
        self.total_decisions += 1
        return target
