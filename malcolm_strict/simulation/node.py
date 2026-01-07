"""
Malcolm Node: 节点模型

实现单个计算节点的完整逻辑:
- 任务接收和调度
- 心跳发送
- 与RL智能体交互
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable
from collections import deque

import sys
sys.path.append('..')
from ..core.task import Task, TaskResult
from ..core.slack_histogram import SlackTimeHistogram
from ..core.heartbeat import HeartbeatPayload, GlobalStateTable
from ..core.edf_scheduler import EDFScheduler, SchedulerStats
from ..rl.reward import BarrierRewardFunction, BarrierRewardConfig


@dataclass
class NodeConfig:
    """节点配置"""
    
    node_id: int = 0
    
    # 处理能力
    processing_speed: float = 1.0  # 相对速度 (1.0 = 标准)
    num_cores: int = 1
    
    # 队列配置
    queue_capacity: int = 10000
    
    # 调度配置
    enable_edf: bool = True
    enable_preemption: bool = True
    enable_early_drop: bool = True
    
    # 心跳配置
    heartbeat_interval: float = 50.0  # 微秒


class MalcolmNode:
    """
    Malcolm节点
    
    模拟数据中心中的单个计算节点，实现:
    - EDF调度
    - 心跳发送
    - RL决策交互
    """
    
    def __init__(
        self,
        config: Optional[NodeConfig] = None,
        neighbors: Optional[List[int]] = None
    ):
        """
        初始化节点
        
        Args:
            config: 节点配置
            neighbors: 邻居节点ID列表
        """
        self.config = config or NodeConfig()
        self.node_id = self.config.node_id
        self.neighbors = neighbors or []
        
        # 调度器
        self.scheduler = EDFScheduler(
            node_id=self.node_id,
            capacity=self.config.queue_capacity,
            enable_preemption=self.config.enable_preemption,
            enable_early_drop=self.config.enable_early_drop
        )
        
        # 全局状态视图
        num_nodes = len(self.neighbors) + 1
        self.gst = GlobalStateTable(num_nodes)
        
        # 奖励函数
        self.reward_func = BarrierRewardFunction()
        
        # 状态
        self.current_time = 0.0
        self.last_heartbeat_time = 0.0
        
        # 结果收集
        self.completed_tasks: List[TaskResult] = []
        self.dropped_tasks: List[Task] = []
        
        # 统计
        self.total_received = 0
        self.total_offloaded = 0
    
    def receive_task(self, task: Task) -> bool:
        """
        接收任务
        
        Args:
            task: 到达的任务
            
        Returns:
            是否成功接收
        """
        task.source_node = self.node_id
        self.total_received += 1
        return self.scheduler.submit_task(task)
    
    def offload_task(self, task: Task, target_node_id: int) -> bool:
        """
        卸载任务到其他节点
        
        Args:
            task: 要卸载的任务
            target_node_id: 目标节点ID
            
        Returns:
            是否成功 (仿真中总是成功)
        """
        self.total_offloaded += 1
        # 在实际实现中，这里会通过RDMA发送任务
        return True
    
    def step(self, current_time: float, delta_time: float = 1.0) -> List[TaskResult]:
        """
        执行一个仿真步骤
        
        Args:
            current_time: 当前时间
            delta_time: 时间步长
            
        Returns:
            本步完成的任务结果列表
        """
        self.current_time = current_time
        results = []
        
        # 1. 处理入队任务
        dropped = self.scheduler.process_ingress(current_time)
        for task in dropped:
            self.dropped_tasks.append(task)
        
        # 2. 检查当前任务是否完成
        if self.scheduler.current_task is not None:
            task = self.scheduler.current_task
            elapsed = current_time - self.scheduler.current_task_start_time
            
            # 根据处理速度调整
            effective_elapsed = elapsed * self.config.processing_speed
            
            if effective_elapsed >= task.remaining_time:
                # 任务完成
                completed = self.scheduler.complete_task(current_time)
                if completed:
                    result = self._create_result(completed)
                    results.append(result)
                    self.completed_tasks.append(result)
        
        # 3. 如果没有当前任务，获取下一个
        if self.scheduler.current_task is None:
            next_task = self.scheduler.get_next_task(current_time)
            if next_task is not None:
                self.scheduler.start_task(next_task, current_time)
        
        # 4. 检查是否需要发送心跳
        if current_time - self.last_heartbeat_time >= self.config.heartbeat_interval:
            self._send_heartbeat(current_time)
        
        return results
    
    def _create_result(self, task: Task) -> TaskResult:
        """创建任务结果"""
        latency = task.latency() or 0.0
        slack = task.final_slack() or 0.0
        
        return TaskResult(
            task=task,
            success=slack >= 0,
            latency=latency,
            slack=slack,
            node_id=self.node_id
        )
    
    def _send_heartbeat(self, current_time: float):
        """发送心跳"""
        sth = self.scheduler.local_sth
        
        # 获取百分位松弛时间，处理无穷大情况
        slack_p10 = sth.get_percentile_slack(10)
        slack_p50 = sth.get_percentile_slack(50)
        
        # 限制在合理范围内，防止溢出
        max_slack = 1000000  # 1秒
        slack_p10 = min(max(slack_p10, -max_slack), max_slack) if not np.isinf(slack_p10) else 0
        slack_p50 = min(max(slack_p50, -max_slack), max_slack) if not np.isinf(slack_p50) else 0
        
        payload = HeartbeatPayload(
            node_id=self.node_id,
            load_factor=int(self.scheduler.get_load_factor(current_time) * 1000),
            slack_p10=int(slack_p10),
            slack_p50=int(slack_p50),
            queue_len=self.scheduler.get_queue_length()
        )
        
        # 设置标志
        if sth.get_panic_ratio() > 0:
            payload.set_panic()
        if self.scheduler.get_queue_length() == 0:
            payload.set_idle()
        if self.scheduler.get_load_factor(current_time) > 0.9:
            payload.set_overload()
        
        # 更新本地GST
        self.gst.update(payload, current_time)
        
        self.last_heartbeat_time = current_time
        
        return payload
    
    def receive_heartbeat(self, payload: HeartbeatPayload, timestamp: float):
        """接收其他节点的心跳"""
        self.gst.update(payload, timestamp)
    
    def get_state(self) -> np.ndarray:
        """
        获取节点状态向量 (用于RL输入)
        
        Returns:
            状态向量
        """
        # 本地STH特征
        local_features = self.scheduler.local_sth.to_feature_vector()
        
        # 全局状态特征
        global_features = self.gst.get_state_matrix().flatten()
        
        # 合并
        return np.concatenate([local_features, global_features])
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        completed = len(self.completed_tasks)
        on_time = sum(1 for r in self.completed_tasks if r.success)
        
        latencies = [r.latency for r in self.completed_tasks]
        
        return {
            'node_id': self.node_id,
            'total_received': self.total_received,
            'total_offloaded': self.total_offloaded,
            'total_completed': completed,
            'on_time': on_time,
            'dropped': len(self.dropped_tasks),
            'miss_rate': 1 - (on_time / completed) if completed > 0 else 0,
            'mean_latency': np.mean(latencies) if latencies else 0,
            'p99_latency': np.percentile(latencies, 99) if latencies else 0,
            'p999_latency': np.percentile(latencies, 99.9) if len(latencies) >= 1000 else 0,
            'scheduler_stats': self.scheduler.stats.copy()
        }
    
    def reset(self):
        """重置节点状态"""
        self.scheduler = EDFScheduler(
            node_id=self.node_id,
            capacity=self.config.queue_capacity,
            enable_preemption=self.config.enable_preemption,
            enable_early_drop=self.config.enable_early_drop
        )
        
        self.current_time = 0.0
        self.last_heartbeat_time = 0.0
        self.completed_tasks.clear()
        self.dropped_tasks.clear()
        self.total_received = 0
        self.total_offloaded = 0
