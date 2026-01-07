"""
Power-of-d Choices: d选择的能力

经典的随机化负载均衡算法。
通过只采样d个节点来减少探测开销，同时利用"两选择的力量"获得近似最优性能。

参考:
- Mitzenmacher, "The Power of Two Choices in Randomized Load Balancing", 2001
"""

import numpy as np
from typing import Optional
import time

from .base import LoadBalancer, GlobalState

import sys
sys.path.append('..')
from ..core.task import Task


class PowerOfDBalancer(LoadBalancer):
    """
    Power-of-d Choices 负载均衡器（现实版本）
    
    实现逻辑:
    1. 随机采样d个节点
    2. 探测这d个节点的负载（有RTT延迟）
    3. 选择负载最小者
    
    优势:
    - O(d)的探测开销，通常d=2就足够好
    - 相比JSQ大幅减少协调成本
    
    劣势:
    - 对异构节点不敏感
    - 可能错过最优节点
    - 仍然存在探测延迟（虽然比JSQ小）
    """
    
    def __init__(
        self,
        num_nodes: int,
        d: int = 2,
        probe_delay_us: float = 5.0,      # 单次探测延迟（微秒）
        network_jitter_us: float = 1.0,   # 网络抖动（微秒）
        use_load_factor: bool = False,
        enable_realistic_delays: bool = True,
        **kwargs
    ):
        """
        初始化Power-of-d均衡器
        
        Args:
            num_nodes: 节点数量
            d: 采样数量 (默认2)
            probe_delay_us: 单次探测延迟 (微秒)
            network_jitter_us: 网络抖动标准差 (微秒)
            use_load_factor: 是否使用负载因子而非队列长度
            enable_realistic_delays: 是否启用真实延迟模拟
        """
        super().__init__(num_nodes, **kwargs)
        self.name = f"Power-of-{d}-Realistic" if enable_realistic_delays else f"Power-of-{d}-Ideal"
        self.d = min(d, num_nodes)
        self.probe_delay_us = probe_delay_us
        self.network_jitter_us = network_jitter_us
        self.use_load_factor = use_load_factor
        self.enable_realistic_delays = enable_realistic_delays
        
        # 统计信息
        self.total_probe_overhead_us = 0.0
        self.sample_misses = 0  # 采样错过最优节点的次数
    
    def schedule(self, task: Task, global_state: GlobalState) -> int:
        """
        从d个随机节点中选择负载最小者（考虑探测开销）
        
        Args:
            task: 待调度任务
            global_state: 全局状态视图
            
        Returns:
            目标节点ID
        """
        start_time = time.perf_counter()
        
        # 1. 随机采样d个节点
        candidates = self.rng.choice(
            self.num_nodes, 
            size=min(self.d, self.num_nodes),
            replace=False
        )
        
        # 2. 模拟探测延迟（并行探测，总延迟 = max(所有RTT)）
        if self.enable_realistic_delays:
            probe_overhead = self.probe_delay_us + self.rng.normal(0, self.network_jitter_us)
            probe_overhead = max(0, probe_overhead)
            self.total_probe_overhead_us += probe_overhead
        
        # 3. 获取这些节点的负载
        if self.use_load_factor:
            loads = global_state.get_load_factors()[candidates]
        else:
            loads = global_state.get_queue_lengths()[candidates]
        
        # 4. 选择负载最小的
        best_idx = np.argmin(loads)
        target = candidates[best_idx]
        
        # 5. 检查是否错过全局最优（用于分析）
        if self.enable_realistic_delays:
            all_loads = global_state.get_queue_lengths()
            global_best = np.argmin(all_loads)
            if global_best not in candidates:
                self.sample_misses += 1
        
        # 6. 记录统计
        decision_time = (time.perf_counter() - start_time) * 1e6
        if self.enable_realistic_delays:
            decision_time += probe_overhead
        self.decision_times.append(decision_time)
        self.total_decisions += 1
        
        return int(target)
    
    def get_effective_delay(self) -> float:
        """
        获取有效探测延迟
        
        Power-of-d 只需要探测 d 个节点
        """
        if not self.enable_realistic_delays:
            return 0.0
        # 并行探测 d 个节点，RTT
        return self.probe_delay_us * 2
    
    def get_stats(self):
        """获取扩展统计信息"""
        base_stats = super().get_stats()
        base_stats.update({
            'total_probe_overhead_us': self.total_probe_overhead_us,
            'avg_probe_overhead_us': self.total_probe_overhead_us / max(self.total_decisions, 1),
            'sample_misses': self.sample_misses,
            'sample_miss_rate': self.sample_misses / max(self.total_decisions, 1),
            'effective_delay_us': self.get_effective_delay(),
            'd_value': self.d
        })
        return base_stats
        """获取有效决策延迟"""
        return self.probe_delay * 2  # RTT


class AdaptivePowerOfDBalancer(PowerOfDBalancer):
    """
    自适应Power-of-d
    
    根据系统负载动态调整d的值:
    - 低负载: 使用较小的d，减少开销
    - 高负载: 使用较大的d，提高选择质量
    """
    
    def __init__(
        self,
        num_nodes: int,
        d_min: int = 2,
        d_max: int = 8,
        load_threshold: float = 0.7,
        **kwargs
    ):
        """
        初始化自适应Power-of-d
        
        Args:
            num_nodes: 节点数量
            d_min: 最小采样数
            d_max: 最大采样数
            load_threshold: 负载阈值
        """
        super().__init__(num_nodes, d=d_min, **kwargs)
        self.name = "Adaptive-Power-of-d"
        self.d_min = d_min
        self.d_max = d_max
        self.load_threshold = load_threshold
    
    def schedule(self, task: Task, global_state: GlobalState) -> int:
        """
        自适应选择d值并调度
        """
        # 计算平均负载
        avg_load = global_state.get_load_factors().mean()
        
        # 根据负载调整d
        if avg_load > self.load_threshold:
            self.d = self.d_max
        else:
            load_ratio = avg_load / self.load_threshold
            self.d = int(self.d_min + (self.d_max - self.d_min) * load_ratio)
        
        self.d = max(self.d_min, min(self.d, self.d_max))
        
        return super().schedule(task, global_state)


class SlackAwarePowerOfDBalancer(PowerOfDBalancer):
    """
    松弛时间感知的Power-of-d
    
    不仅考虑队列长度，还考虑各节点的松弛时间分布。
    这是对标准Power-of-d的改进，借鉴了Malcolm-Strict的思想。
    """
    
    def __init__(
        self,
        num_nodes: int,
        d: int = 2,
        slack_weight: float = 0.5,
        **kwargs
    ):
        """
        初始化松弛感知Power-of-d
        
        Args:
            num_nodes: 节点数量
            d: 采样数量
            slack_weight: 松弛时间权重 (0-1)
        """
        super().__init__(num_nodes, d=d, **kwargs)
        self.name = "Slack-Aware-Power-of-d"
        self.slack_weight = slack_weight
    
    def schedule(self, task: Task, global_state: GlobalState) -> int:
        """
        综合考虑负载和松弛时间
        
        评分 = (1-w) * normalized_load + w * (-normalized_slack)
        选择评分最低的节点
        """
        # 随机采样d个节点
        candidates = self.rng.choice(
            self.num_nodes,
            size=min(self.d, self.num_nodes),
            replace=False
        )
        
        # 获取负载和松弛时间
        loads = global_state.get_load_factors()[candidates]
        slack_p10 = global_state.get_slack_p10()[candidates]
        
        # 归一化
        load_norm = loads / (loads.max() + 1e-6)
        slack_norm = slack_p10 / (np.abs(slack_p10).max() + 1e-6)
        
        # 计算综合评分 (越低越好)
        # 高负载不好，低松弛时间不好
        scores = ((1 - self.slack_weight) * load_norm - 
                  self.slack_weight * slack_norm)
        
        # 选择评分最低的
        best_idx = np.argmin(scores)
        target = candidates[best_idx]
        
        self.total_decisions += 1
        
        return int(target)
