"""
Task: 任务数据结构定义

包含任务的基本属性:
- 到达时间
- 服务时间估计
- 绝对截止时间
- 松弛时间计算
"""

import uuid
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Task:
    """
    微秒级任务定义
    
    Attributes:
        id: 任务唯一标识符
        arrival_time: 任务到达时间 (微秒)
        service_time_est: 预估服务时间 (微秒)
        absolute_deadline: 绝对截止时间 (微秒)
        remaining_time: 剩余服务时间 (微秒)
        source_node: 源节点ID
        priority: 优先级 (用于EDF调度)
    """
    
    arrival_time: float  # 微秒
    service_time_est: float  # 微秒
    absolute_deadline: float  # 微秒
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    remaining_time: Optional[float] = None
    source_node: Optional[int] = None
    priority: float = 0.0
    
    # 执行状态跟踪
    start_time: Optional[float] = None
    completion_time: Optional[float] = None
    is_completed: bool = False
    is_dropped: bool = False
    
    def __post_init__(self):
        """初始化剩余时间"""
        if self.remaining_time is None:
            self.remaining_time = self.service_time_est
        # EDF优先级就是截止时间 (越小越紧急)
        self.priority = self.absolute_deadline
    
    def slack(self, current_time: float) -> float:
        """
        计算当前松弛时间
        
        松弛时间 = 截止时间 - (当前时间 + 预估剩余服务时间)
        正值表示有余裕，负值表示已经违约
        
        Args:
            current_time: 当前时间戳 (微秒)
            
        Returns:
            松弛时间 (微秒)
        """
        return self.absolute_deadline - (current_time + self.remaining_time)
    
    def latency(self) -> Optional[float]:
        """
        计算任务延迟 (完成时间 - 到达时间)
        
        Returns:
            任务延迟 (微秒), 如果未完成则返回None
        """
        if self.completion_time is not None:
            return self.completion_time - self.arrival_time
        return None
    
    def is_deadline_missed(self) -> bool:
        """检查是否已违约"""
        if self.completion_time is not None:
            return self.completion_time > self.absolute_deadline
        return False
    
    def final_slack(self) -> Optional[float]:
        """
        计算完成时的最终松弛时间
        
        Returns:
            最终松弛时间 (微秒), 正值表示按时完成
        """
        if self.completion_time is not None:
            return self.absolute_deadline - self.completion_time
        return None
    
    def __lt__(self, other: 'Task') -> bool:
        """用于优先队列比较 (EDF: 按截止时间排序)"""
        return self.absolute_deadline < other.absolute_deadline
    
    def __repr__(self) -> str:
        return (f"Task(id={self.id}, arrival={self.arrival_time:.1f}μs, "
                f"service={self.service_time_est:.1f}μs, "
                f"deadline={self.absolute_deadline:.1f}μs)")


@dataclass
class TaskResult:
    """任务执行结果"""
    task: Task
    success: bool
    latency: float
    slack: float
    node_id: int
    
    @property
    def missed_deadline(self) -> bool:
        return self.slack < 0
