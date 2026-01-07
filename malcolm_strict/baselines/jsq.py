"""
JSQ (Join-Shortest-Queue): 加入最短队列

经典的负载均衡算法，理论上在同构系统中最优。
但在分布式系统中受限于O(N)的探测开销和信息陈旧性。
"""

import numpy as np
from typing import Optional
import time

from .base import LoadBalancer, GlobalState

import sys
sys.path.append('..')
from ..core.task import Task


class JSQBalancer(LoadBalancer):
    """
    Join-Shortest-Queue 负载均衡器（现实版本）
    
    实现逻辑:
    1. 并行查询所有节点的队列长度（RTT延迟）
    2. 选择队列最短的节点
    3. 如果有多个相同长度，随机选择
    
    微秒级真实开销:
    - 探测延迟: 每个节点 ~5μs RTT（RDMA读取）
    - 并行探测总延迟: max(所有RTT) ≈ 5-10μs
    - 信息陈旧性: 探测时刻 vs. 调度时刻可能相差数十μs
    - 惊群效应: 多个调度器同时发现"最短队列"并涌入
    """
    
    def __init__(
        self,
        num_nodes: int,
        probe_delay_us: float = 5.0,      # 单次探测延迟 (微秒)
        network_jitter_us: float = 2.0,   # 网络抖动 (微秒)
        staleness_penalty: float = 0.1,   # 信息陈旧惩罚系数
        enable_realistic_delays: bool = True,  # 是否启用真实延迟
        **kwargs
    ):
        """
        初始化JSQ均衡器
        
        Args:
            num_nodes: 节点数量
            probe_delay_us: 单次探测延迟 (微秒)
            network_jitter_us: 网络抖动标准差 (微秒)
            staleness_penalty: 陈旧信息带来的额外队列长度估计误差
            enable_realistic_delays: 是否启用真实延迟模拟
        """
        super().__init__(num_nodes, **kwargs)
        self.name = "JSQ-Realistic" if enable_realistic_delays else "JSQ-Ideal"
        self.probe_delay_us = probe_delay_us
        self.network_jitter_us = network_jitter_us
        self.staleness_penalty = staleness_penalty
        self.enable_realistic_delays = enable_realistic_delays
        
        # 统计信息
        self.total_probe_overhead_us = 0.0
        self.herd_collisions = 0  # 惊群冲突次数
    
    def schedule(self, task: Task, global_state: GlobalState) -> int:
        """
        选择队列最短的节点（考虑真实开销）
        
        Args:
            task: 待调度任务
            global_state: 全局状态视图
            
        Returns:
            目标节点ID
        """
        start_time = time.perf_counter()
        
        # 1. 模拟探测延迟
        if self.enable_realistic_delays:
            # 并行探测所有节点，总延迟 = max(所有RTT) + 网络抖动
            probe_overhead = self.probe_delay_us + self.rng.normal(0, self.network_jitter_us)
            probe_overhead = max(0, probe_overhead)  # 确保非负
            self.total_probe_overhead_us += probe_overhead
            
            # 在真实系统中，这个延迟会影响任务的等待时间
            # 我们通过增加任务的"虚拟到达时间"来模拟
            # task.arrival_time += probe_overhead  # 注意：这会修改任务对象
        
        # 2. 获取队列长度（可能包含陈旧信息）
        queue_lengths = global_state.get_queue_lengths()
        
        # 3. 模拟信息陈旧性：假设信息有 staleness 微秒的延迟
        # 在此期间，每个节点可能又接收了新任务
        if self.enable_realistic_delays:
            staleness = global_state.staleness if hasattr(global_state, 'staleness') else None
            if staleness is not None:
                # 根据陈旧度估计队列长度的潜在增长
                # 假设平均到达率 λ，则 ΔQ ≈ λ * staleness
                estimated_growth = staleness * self.staleness_penalty
                queue_lengths = queue_lengths + estimated_growth
        
        # 4. 找到最短队列
        min_length = queue_lengths.min()
        candidates = np.where(queue_lengths == min_length)[0]
        
        # 5. 检测惊群效应：如果多个候选节点，可能发生冲突
        if len(candidates) > 1:
            self.herd_collisions += 1
        
        # 6. 随机打破平局
        target = self.rng.choice(candidates)
        
        # 7. 记录决策时间
        decision_time = (time.perf_counter() - start_time) * 1e6  # 转微秒
        if self.enable_realistic_delays:
            decision_time += probe_overhead  # 包含探测开销
        self.decision_times.append(decision_time)
        self.total_decisions += 1
        
        return int(target)
    
    def get_effective_delay(self) -> float:
        """
        获取有效决策延迟
        
        在真实系统中，JSQ需要探测所有节点
        总延迟 = max(所有探测RTT) + 处理时间
        """
        if not self.enable_realistic_delays:
            return 0.0
        # 假设并行探测，RTT = probe_delay * 2
        return self.probe_delay_us * 2
    
    def get_stats(self):
        """获取扩展统计信息"""
        base_stats = super().get_stats()
        base_stats.update({
            'total_probe_overhead_us': self.total_probe_overhead_us,
            'avg_probe_overhead_us': self.total_probe_overhead_us / max(self.total_decisions, 1),
            'herd_collisions': self.herd_collisions,
            'herd_collision_rate': self.herd_collisions / max(self.total_decisions, 1),
            'effective_delay_us': self.get_effective_delay()
        })
        return base_stats


class WeightedJSQBalancer(JSQBalancer):
    """
    加权JSQ
    
    考虑节点处理能力的JSQ变体
    """
    
    def __init__(
        self,
        num_nodes: int,
        node_weights: Optional[np.ndarray] = None,
        **kwargs
    ):
        """
        初始化加权JSQ
        
        Args:
            num_nodes: 节点数量
            node_weights: 节点权重 (处理能力)
        """
        super().__init__(num_nodes, **kwargs)
        self.name = "Weighted-JSQ"
        
        if node_weights is None:
            self.node_weights = np.ones(num_nodes)
        else:
            self.node_weights = node_weights
    
    def schedule(self, task: Task, global_state: GlobalState) -> int:
        """
        选择加权负载最小的节点
        
        加权负载 = 队列长度 / 节点权重
        """
        queue_lengths = global_state.get_queue_lengths()
        weighted_loads = queue_lengths / self.node_weights
        
        # 找到最小加权负载
        min_load = weighted_loads.min()
        candidates = np.where(np.isclose(weighted_loads, min_load))[0]
        
        target = self.rng.choice(candidates)
        self.total_decisions += 1
        
        return int(target)
