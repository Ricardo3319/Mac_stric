"""
Slack Time Histogram (STH): 松弛时间直方图

核心数据结构，用于捕捉任务紧急程度的分布特征。
采用混合对数分箱策略:
- 危险区域 (临近截止时间): 高分辨率线性分箱
- 安全区域 (松弛时间充裕): 对数压缩分箱

设计目的:
- 使RL智能体能够感知任务紧急程度的分布
- 替代传统的标量负载表示
- 支持CVaR风险度量计算
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import math


@dataclass
class SlackTimeHistogram:
    """
    松弛时间直方图
    
    分箱策略 (混合对数分箱):
    - Bucket 0: Panic区 (s < 0, 已违约)
    - Bucket 1-10: Critical区 (0 <= s < 20μs, 线性分箱, 步长2μs)
    - Bucket 11-15: Safe区 (s >= 20μs, 对数分箱)
    
    Attributes:
        num_buckets: 桶数量 (默认16, 适配SIMD指令集)
        delta_fine: 危险区精度 (默认2μs)
        t_critical: 危险区上限 (默认20μs)
        buckets: 各桶中的任务计数
    """
    
    num_buckets: int = 16
    delta_fine: float = 2.0  # 微秒
    t_critical: float = 20.0  # 微秒
    
    # 内部状态
    buckets: np.ndarray = field(default_factory=lambda: np.zeros(16, dtype=np.uint32))
    total_tasks: int = 0
    min_slack_us: float = float('inf')
    sum_load_us: float = 0.0
    
    def __post_init__(self):
        """初始化桶数组"""
        if not isinstance(self.buckets, np.ndarray):
            self.buckets = np.zeros(self.num_buckets, dtype=np.uint32)
        self.n_fine = int(self.t_critical / self.delta_fine)  # 线性区桶数
    
    def reset(self):
        """重置直方图"""
        self.buckets.fill(0)
        self.total_tasks = 0
        self.min_slack_us = float('inf')
        self.sum_load_us = 0.0
    
    def get_bin_index(self, slack_us: float) -> int:
        """
        将松弛时间映射到桶索引
        
        分箱函数 B(s):
        - s < 0: Panic桶 (索引0)
        - 0 <= s < T_critical: Critical区线性分箱 (索引1 - n_fine)
        - s >= T_critical: Safe区对数分箱 (索引 n_fine+1 - num_buckets-1)
        
        Args:
            slack_us: 松弛时间 (微秒)
            
        Returns:
            桶索引 (0 到 num_buckets-1)
        """
        if slack_us < 0:
            return 0  # Panic桶: 已违约
        
        if slack_us < self.t_critical:
            # Critical区: 线性分箱
            idx = 1 + int(slack_us / self.delta_fine)
            return min(idx, self.n_fine)
        
        # Safe区: 对数分箱
        # 使用快速整数log2近似
        if slack_us <= 0:
            return self.n_fine + 1
        
        log_val = int(math.log2(max(slack_us, 1)))
        base_log = int(math.log2(self.t_critical))
        idx = self.n_fine + 1 + (log_val - base_log)
        
        return min(max(idx, self.n_fine + 1), self.num_buckets - 1)
    
    def add_task(self, slack_us: float, service_time_us: float = 0.0):
        """
        添加任务到直方图
        
        Args:
            slack_us: 任务松弛时间 (微秒)
            service_time_us: 任务服务时间 (微秒)
        """
        idx = self.get_bin_index(slack_us)
        self.buckets[idx] += 1
        self.total_tasks += 1
        self.sum_load_us += service_time_us
        
        if slack_us < self.min_slack_us:
            self.min_slack_us = slack_us
    
    def remove_task(self, slack_us: float, service_time_us: float = 0.0):
        """
        从直方图中移除任务
        
        Args:
            slack_us: 任务松弛时间 (微秒)
            service_time_us: 任务服务时间 (微秒)
        """
        idx = self.get_bin_index(slack_us)
        if self.buckets[idx] > 0:
            self.buckets[idx] -= 1
            self.total_tasks -= 1
            self.sum_load_us -= service_time_us
    
    def get_percentile_slack(self, percentile: float) -> float:
        """
        计算指定分位数的松弛时间
        
        Args:
            percentile: 分位数 (0-100)
            
        Returns:
            该分位数对应的松弛时间估计 (微秒)
        """
        if self.total_tasks == 0:
            return float('inf')
        
        target_count = int(self.total_tasks * percentile / 100.0)
        cumsum = 0
        
        for idx in range(self.num_buckets):
            cumsum += self.buckets[idx]
            if cumsum >= target_count:
                # 返回该桶的代表性松弛时间
                return self._get_bucket_representative(idx)
        
        return float('inf')
    
    def _get_bucket_representative(self, idx: int) -> float:
        """获取桶的代表性松弛时间值"""
        if idx == 0:
            return -10.0  # Panic区，代表违约
        
        if idx <= self.n_fine:
            # Critical区: 返回桶中心
            return (idx - 1) * self.delta_fine + self.delta_fine / 2
        
        # Safe区: 返回对数区间中心
        base_log = int(math.log2(self.t_critical))
        log_offset = idx - self.n_fine - 1
        low = 2 ** (base_log + log_offset)
        high = 2 ** (base_log + log_offset + 1)
        return (low + high) / 2
    
    def get_panic_ratio(self) -> float:
        """获取已违约任务的比例"""
        if self.total_tasks == 0:
            return 0.0
        return self.buckets[0] / self.total_tasks
    
    def get_critical_ratio(self) -> float:
        """获取处于危险区的任务比例"""
        if self.total_tasks == 0:
            return 0.0
        critical_count = np.sum(self.buckets[1:self.n_fine + 1])
        return critical_count / self.total_tasks
    
    def to_normalized_vector(self) -> np.ndarray:
        """
        将直方图转换为归一化向量 (用于RL输入)
        
        Returns:
            归一化的直方图向量 (概率分布)
        """
        if self.total_tasks == 0:
            return np.zeros(self.num_buckets, dtype=np.float32)
        return self.buckets.astype(np.float32) / self.total_tasks
    
    def to_feature_vector(self) -> np.ndarray:
        """
        转换为特征向量 (包含额外统计信息)
        
        Returns:
            特征向量 [归一化直方图, 总任务数, 最小松弛, 总负载]
        """
        norm_hist = self.to_normalized_vector()
        stats = np.array([
            self.total_tasks / 1000.0,  # 归一化任务数
            min(self.min_slack_us / 100.0, 10.0),  # 归一化最小松弛
            self.sum_load_us / 10000.0,  # 归一化负载
        ], dtype=np.float32)
        
        return np.concatenate([norm_hist, stats])
    
    def copy(self) -> 'SlackTimeHistogram':
        """创建深拷贝"""
        new_sth = SlackTimeHistogram(
            num_buckets=self.num_buckets,
            delta_fine=self.delta_fine,
            t_critical=self.t_critical
        )
        new_sth.buckets = self.buckets.copy()
        new_sth.total_tasks = self.total_tasks
        new_sth.min_slack_us = self.min_slack_us
        new_sth.sum_load_us = self.sum_load_us
        return new_sth
    
    def __repr__(self) -> str:
        return (f"SlackTimeHistogram(total={self.total_tasks}, "
                f"min_slack={self.min_slack_us:.1f}μs, "
                f"panic_ratio={self.get_panic_ratio():.2%})")


def create_sth_from_tasks(tasks: List, current_time: float) -> SlackTimeHistogram:
    """
    从任务列表创建松弛时间直方图
    
    Args:
        tasks: 任务列表
        current_time: 当前时间
        
    Returns:
        SlackTimeHistogram实例
    """
    sth = SlackTimeHistogram()
    for task in tasks:
        slack = task.slack(current_time)
        sth.add_task(slack, task.service_time_est)
    return sth
