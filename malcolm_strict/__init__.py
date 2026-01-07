"""
Malcolm-Strict: 面向微秒级尾延迟保证的分布式机架级调度架构

核心技术革新:
1. 松弛时间直方图 (Slack Time Histogram) - 感知任务紧急程度分布
2. 分布强化学习 (IQN) - 对延迟分布的尾部风险进行建模和优化
3. EDF调度 + 障碍奖励函数 - 为硬性截止时间提供近似保证
"""

__version__ = "1.0.0"
__author__ = "Malcolm-Strict Team"

from .core.task import Task
from .core.slack_histogram import SlackTimeHistogram
from .core.heartbeat import HeartbeatPayload
from .core.edf_scheduler import EDFScheduler

__all__ = [
    "Task",
    "SlackTimeHistogram", 
    "HeartbeatPayload",
    "EDFScheduler",
]
