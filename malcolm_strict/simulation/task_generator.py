"""
Task Generator: 任务生成器

支持多种工作负载分布:
- Poisson到达
- Pareto/Bounded Pareto服务时间 (重尾分布)
- 周期性微突发 (Micro-bursts)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Generator, Optional, List, Callable
from enum import Enum

import sys
sys.path.append('..')
from ..core.task import Task


class ArrivalDistribution(Enum):
    """到达时间分布类型"""
    POISSON = "poisson"
    DETERMINISTIC = "deterministic"
    BURSTY = "bursty"


class ServiceDistribution(Enum):
    """服务时间分布类型"""
    EXPONENTIAL = "exponential"
    PARETO = "pareto"
    BOUNDED_PARETO = "bounded_pareto"
    LOGNORMAL = "lognormal"
    BIMODAL = "bimodal"


@dataclass
class WorkloadConfig:
    """工作负载配置"""
    
    # 到达过程
    arrival_dist: ArrivalDistribution = ArrivalDistribution.POISSON
    arrival_rate: float = 10000.0  # 任务/秒 (转换为μs: 0.01任务/μs)
    
    # 服务时间分布
    service_dist: ServiceDistribution = ServiceDistribution.BOUNDED_PARETO
    
    # 服务时间参数 (微秒)
    mean_service_time: float = 10.0  # 平均服务时间
    
    # Pareto参数
    pareto_alpha: float = 1.5  # 形状参数 (越小尾部越重)
    pareto_xm: float = 5.0  # 最小值
    pareto_xmax: float = 1000.0  # Bounded Pareto最大值
    
    # Lognormal参数
    lognormal_sigma: float = 1.0
    
    # Bimodal参数 (短任务+长任务混合)
    bimodal_short_mean: float = 5.0
    bimodal_long_mean: float = 500.0
    bimodal_short_ratio: float = 0.9  # 90%短任务
    
    # 截止时间
    deadline_factor: float = 3.0  # D = arrival + factor * service_time
    deadline_jitter: float = 0.1  # 截止时间随机扰动
    
    # 微突发配置
    burst_interval: float = 100000.0  # 突发间隔 (μs = 100ms)
    burst_size: int = 100  # 每次突发的任务数
    burst_service_time: float = 10.0  # 突发任务的服务时间
    burst_deadline: float = 50.0  # 突发任务的紧迫截止时间
    
    # 随机种子
    seed: Optional[int] = None


class TaskGenerator:
    """
    任务生成器
    
    根据配置生成符合指定分布的任务流
    """
    
    def __init__(self, config: Optional[WorkloadConfig] = None):
        """
        初始化任务生成器
        
        Args:
            config: 工作负载配置
        """
        self.config = config or WorkloadConfig()
        self.rng = np.random.RandomState(self.config.seed)
        
        # 状态
        self.current_time = 0.0
        self.task_count = 0
        self.next_burst_time = self.config.burst_interval
        
        # 预计算Pareto分布参数
        self._setup_distributions()
    
    def _setup_distributions(self):
        """初始化分布参数"""
        # 转换到达率: 任务/秒 -> 任务/微秒
        self.arrival_rate_us = self.config.arrival_rate / 1e6
        
        # Bounded Pareto归一化常数
        if self.config.service_dist == ServiceDistribution.BOUNDED_PARETO:
            alpha = self.config.pareto_alpha
            xm = self.config.pareto_xm
            xmax = self.config.pareto_xmax
            
            # 计算均值 (用于验证)
            if alpha != 1:
                self.pareto_mean = (
                    alpha * xm**alpha / (alpha - 1) *
                    (1/xm**(alpha-1) - 1/xmax**(alpha-1)) /
                    (1 - (xm/xmax)**alpha)
                )
            else:
                self.pareto_mean = xm * np.log(xmax/xm) / (1 - xm/xmax)
    
    def generate_interarrival_time(self) -> float:
        """
        生成到达间隔时间
        
        Returns:
            下一个任务到达的时间间隔 (微秒)
        """
        if self.config.arrival_dist == ArrivalDistribution.POISSON:
            return self.rng.exponential(1.0 / self.arrival_rate_us)
        
        elif self.config.arrival_dist == ArrivalDistribution.DETERMINISTIC:
            return 1.0 / self.arrival_rate_us
        
        elif self.config.arrival_dist == ArrivalDistribution.BURSTY:
            # 两状态模型：正常状态和突发状态
            if self.current_time >= self.next_burst_time:
                # 进入突发状态
                return 0.1  # 极短间隔
            return self.rng.exponential(1.0 / self.arrival_rate_us)
        
        return 1.0 / self.arrival_rate_us
    
    def generate_service_time(self) -> float:
        """
        生成服务时间
        
        Returns:
            任务服务时间 (微秒)
        """
        dist = self.config.service_dist
        
        if dist == ServiceDistribution.EXPONENTIAL:
            return self.rng.exponential(self.config.mean_service_time)
        
        elif dist == ServiceDistribution.PARETO:
            # 标准Pareto分布
            alpha = self.config.pareto_alpha
            xm = self.config.pareto_xm
            return xm / (self.rng.uniform() ** (1/alpha))
        
        elif dist == ServiceDistribution.BOUNDED_PARETO:
            # Bounded Pareto: 截断的Pareto分布
            alpha = self.config.pareto_alpha
            xm = self.config.pareto_xm
            xmax = self.config.pareto_xmax
            
            # 逆变换采样
            u = self.rng.uniform()
            ratio = (xm / xmax) ** alpha
            return xm / ((1 - u * (1 - ratio)) ** (1/alpha))
        
        elif dist == ServiceDistribution.LOGNORMAL:
            # Lognormal分布
            mu = np.log(self.config.mean_service_time) - 0.5 * self.config.lognormal_sigma**2
            return self.rng.lognormal(mu, self.config.lognormal_sigma)
        
        elif dist == ServiceDistribution.BIMODAL:
            # 双峰分布：短任务+长任务
            if self.rng.uniform() < self.config.bimodal_short_ratio:
                return self.rng.exponential(self.config.bimodal_short_mean)
            else:
                return self.rng.exponential(self.config.bimodal_long_mean)
        
        return self.config.mean_service_time
    
    def generate_deadline(self, arrival_time: float, service_time: float) -> float:
        """
        生成截止时间
        
        D = arrival + factor * service_time * (1 + jitter)
        
        Args:
            arrival_time: 到达时间
            service_time: 服务时间
            
        Returns:
            绝对截止时间 (微秒)
        """
        factor = self.config.deadline_factor
        jitter = self.config.deadline_jitter
        
        # 添加随机扰动
        effective_factor = factor * (1 + self.rng.uniform(-jitter, jitter))
        
        return arrival_time + effective_factor * service_time
    
    def generate_task(self) -> Task:
        """
        生成单个任务
        
        Returns:
            Task实例
        """
        # 更新到达时间
        interarrival = self.generate_interarrival_time()
        self.current_time += interarrival
        
        # 生成服务时间
        service_time = self.generate_service_time()
        
        # 生成截止时间
        deadline = self.generate_deadline(self.current_time, service_time)
        
        self.task_count += 1
        
        return Task(
            arrival_time=self.current_time,
            service_time_est=service_time,
            absolute_deadline=deadline
        )
    
    def generate_burst(self) -> List[Task]:
        """
        生成微突发任务
        
        Returns:
            突发任务列表
        """
        tasks = []
        burst_arrival = self.current_time
        
        for i in range(self.config.burst_size):
            task = Task(
                arrival_time=burst_arrival + i * 0.1,  # 微小间隔
                service_time_est=self.config.burst_service_time,
                absolute_deadline=burst_arrival + self.config.burst_deadline
            )
            tasks.append(task)
            self.task_count += 1
        
        # 更新下次突发时间
        self.next_burst_time += self.config.burst_interval
        
        return tasks
    
    def generate_stream(
        self,
        duration: Optional[float] = None,
        num_tasks: Optional[int] = None
    ) -> Generator[Task, None, None]:
        """
        生成任务流 (生成器)
        
        Args:
            duration: 仿真持续时间 (微秒)
            num_tasks: 总任务数
            
        Yields:
            Task实例
        """
        generated = 0
        
        while True:
            # 检查终止条件
            if duration is not None and self.current_time >= duration:
                break
            if num_tasks is not None and generated >= num_tasks:
                break
            
            # 检查是否触发突发
            if (self.config.arrival_dist == ArrivalDistribution.BURSTY and
                self.current_time >= self.next_burst_time):
                for task in self.generate_burst():
                    yield task
                    generated += 1
            else:
                yield self.generate_task()
                generated += 1
    
    def reset(self, seed: Optional[int] = None):
        """
        重置生成器状态
        
        Args:
            seed: 新的随机种子
        """
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        else:
            self.rng = np.random.RandomState(self.config.seed)
        
        self.current_time = 0.0
        self.task_count = 0
        self.next_burst_time = self.config.burst_interval
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            'current_time': self.current_time,
            'task_count': self.task_count,
            'arrival_rate': self.config.arrival_rate,
            'service_dist': self.config.service_dist.value,
        }


# 预定义工作负载配置
class WorkloadPresets:
    """预定义工作负载"""
    
    @staticmethod
    def light_tail() -> WorkloadConfig:
        """轻尾工作负载 (指数分布)"""
        return WorkloadConfig(
            service_dist=ServiceDistribution.EXPONENTIAL,
            mean_service_time=10.0,
            deadline_factor=5.0
        )
    
    @staticmethod
    def heavy_tail() -> WorkloadConfig:
        """重尾工作负载 (Pareto, α=1.1)"""
        return WorkloadConfig(
            service_dist=ServiceDistribution.BOUNDED_PARETO,
            pareto_alpha=1.1,
            pareto_xm=5.0,
            pareto_xmax=10000.0,
            deadline_factor=3.0
        )
    
    @staticmethod
    def killer_microsecond() -> WorkloadConfig:
        """杀手级微秒工作负载"""
        return WorkloadConfig(
            arrival_dist=ArrivalDistribution.BURSTY,
            service_dist=ServiceDistribution.BIMODAL,
            bimodal_short_mean=5.0,
            bimodal_long_mean=1000.0,
            bimodal_short_ratio=0.95,
            deadline_factor=2.0,
            burst_interval=50000.0,
            burst_size=200,
            burst_deadline=30.0
        )
    
    @staticmethod
    def datacenter_rpc() -> WorkloadConfig:
        """数据中心RPC工作负载"""
        return WorkloadConfig(
            arrival_rate=100000.0,  # 100K RPS
            service_dist=ServiceDistribution.LOGNORMAL,
            mean_service_time=20.0,
            lognormal_sigma=1.5,
            deadline_factor=3.0
        )
