"""
EDF Scheduler: 最早截止时间优先调度器

实现非抢占式EDF调度，配合过载丢弃机制。
采用双堆架构减少锁竞争:
- Ingress Queue: 无锁环形缓冲区接收新任务
- Ready Heap: 按绝对截止时间排序的待执行任务

设计特点:
- O(log n) 插入和取出
- 延迟修剪 (Lazy Pruning) 处理已违约任务
- 支持协作式抢占
"""

import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List, Callable, Tuple
import threading
import numpy as np

from .task import Task
from .slack_histogram import SlackTimeHistogram


class EDFStore:
    """
    EDF优先队列 (Min-Heap)
    
    按任务的绝对截止时间排序，截止时间最早的任务优先执行。
    支持延迟修剪：在取出任务时检查是否已违约。
    """
    
    def __init__(self, capacity: int = 10000):
        """
        初始化EDF存储
        
        Args:
            capacity: 最大容量
        """
        self.capacity = capacity
        self._heap: List[Tuple[float, int, Task]] = []  # (deadline, counter, task)
        self._counter = 0  # 用于打破相同deadline的ties
        self._lock = threading.Lock()
        
        # 统计信息
        self.dropped_count = 0
        self.deadline_miss_count = 0
    
    def push(self, task: Task) -> bool:
        """
        将任务加入队列
        
        Args:
            task: 要加入的任务
            
        Returns:
            是否成功加入 (容量满时返回False)
        """
        with self._lock:
            if len(self._heap) >= self.capacity:
                return False
            
            entry = (task.absolute_deadline, self._counter, task)
            self._counter += 1
            heapq.heappush(self._heap, entry)
            return True
    
    def pop(self) -> Optional[Task]:
        """
        取出截止时间最早的任务
        
        Returns:
            截止时间最早的任务，队列为空时返回None
        """
        with self._lock:
            if not self._heap:
                return None
            _, _, task = heapq.heappop(self._heap)
            return task
    
    def peek(self) -> Optional[Task]:
        """
        查看但不移除截止时间最早的任务
        
        Returns:
            截止时间最早的任务，队列为空时返回None
        """
        with self._lock:
            if not self._heap:
                return None
            return self._heap[0][2]
    
    def pop_with_pruning(self, current_time: float) -> Tuple[Optional[Task], int]:
        """
        取出任务并进行延迟修剪
        
        移除所有已违约的任务（deadline < current_time），
        返回第一个尚未违约的任务。
        
        Args:
            current_time: 当前时间
            
        Returns:
            (有效任务或None, 修剪掉的任务数)
        """
        pruned = 0
        with self._lock:
            while self._heap:
                deadline, _, task = self._heap[0]
                if deadline < current_time:
                    # 已违约，移除
                    heapq.heappop(self._heap)
                    self.deadline_miss_count += 1
                    pruned += 1
                else:
                    # 找到有效任务
                    heapq.heappop(self._heap)
                    return task, pruned
            
            return None, pruned
    
    def empty(self) -> bool:
        """检查队列是否为空"""
        return len(self._heap) == 0
    
    def __len__(self) -> int:
        """返回队列长度"""
        return len(self._heap)
    
    def get_tasks(self) -> List[Task]:
        """获取所有任务（不保证顺序）"""
        with self._lock:
            return [entry[2] for entry in self._heap]


class RingBuffer:
    """
    无锁环形缓冲区 (用于任务入队)
    
    SPSC (Single Producer Single Consumer) 设计
    """
    
    def __init__(self, capacity: int = 1024):
        """
        初始化环形缓冲区
        
        Args:
            capacity: 缓冲区容量
        """
        self.capacity = capacity
        self._buffer = [None] * capacity
        self._head = 0  # 读指针
        self._tail = 0  # 写指针
    
    def put(self, item) -> bool:
        """
        放入元素
        
        Args:
            item: 要放入的元素
            
        Returns:
            是否成功放入 (满时返回False)
        """
        next_tail = (self._tail + 1) % self.capacity
        if next_tail == self._head:
            return False  # 缓冲区满
        
        self._buffer[self._tail] = item
        self._tail = next_tail
        return True
    
    def get(self) -> Optional[any]:
        """
        取出元素
        
        Returns:
            取出的元素，空时返回None
        """
        if self._head == self._tail:
            return None  # 缓冲区空
        
        item = self._buffer[self._head]
        self._buffer[self._head] = None
        self._head = (self._head + 1) % self.capacity
        return item
    
    def drain(self, max_items: int = 16) -> List:
        """
        批量取出元素
        
        Args:
            max_items: 最大取出数量
            
        Returns:
            取出的元素列表
        """
        items = []
        for _ in range(max_items):
            item = self.get()
            if item is None:
                break
            items.append(item)
        return items
    
    def empty(self) -> bool:
        """检查缓冲区是否为空"""
        return self._head == self._tail
    
    def __len__(self) -> int:
        """返回缓冲区中的元素数量"""
        if self._tail >= self._head:
            return self._tail - self._head
        return self.capacity - self._head + self._tail


class EDFScheduler:
    """
    EDF调度器主类
    
    实现完整的EDF调度逻辑，包括:
    - 任务入队和出队
    - 延迟修剪
    - 过载丢弃 (Early Drop)
    - 协作式抢占
    - 松弛时间直方图维护
    """
    
    # 抢占阈值 (微秒): 只有当新任务比当前任务早这么多时才抢占
    PREEMPTION_THRESHOLD = 5.0
    
    def __init__(
        self,
        node_id: int,
        capacity: int = 10000,
        enable_preemption: bool = True,
        enable_early_drop: bool = True
    ):
        """
        初始化EDF调度器
        
        Args:
            node_id: 节点ID
            capacity: 队列容量
            enable_preemption: 是否启用抢占
            enable_early_drop: 是否启用过载丢弃
        """
        self.node_id = node_id
        self.capacity = capacity
        self.enable_preemption = enable_preemption
        self.enable_early_drop = enable_early_drop
        
        # 双堆架构
        self.ingress_queue = RingBuffer(capacity=1024)
        self.ready_heap = EDFStore(capacity=capacity)
        
        # 当前执行任务
        self.current_task: Optional[Task] = None
        self.current_task_start_time: Optional[float] = None
        
        # 松弛时间直方图
        self.local_sth = SlackTimeHistogram()
        
        # 统计信息
        self.stats = SchedulerStats()
    
    def submit_task(self, task: Task) -> bool:
        """
        提交任务到调度器
        
        Args:
            task: 要提交的任务
            
        Returns:
            是否成功提交
        """
        return self.ingress_queue.put(task)
    
    def process_ingress(self, current_time: float) -> List[Task]:
        """
        处理入队任务
        
        批量处理ingress队列中的新任务，
        进行准入控制并加入ready堆。
        
        Args:
            current_time: 当前时间
            
        Returns:
            被丢弃的任务列表
        """
        dropped_tasks = []
        new_tasks = self.ingress_queue.drain(max_items=16)
        
        for task in new_tasks:
            slack = task.slack(current_time)
            
            # 更新松弛时间直方图
            self.local_sth.add_task(slack, task.service_time_est)
            
            # 过载丢弃：如果slack < 0，直接丢弃
            if self.enable_early_drop and slack < 0:
                task.is_dropped = True
                dropped_tasks.append(task)
                self.stats.early_drops += 1
                continue
            
            # 加入ready堆
            if not self.ready_heap.push(task):
                # 容量满，尝试替换最不紧急的任务
                task.is_dropped = True
                dropped_tasks.append(task)
                self.stats.capacity_drops += 1
        
        return dropped_tasks
    
    def get_next_task(self, current_time: float) -> Optional[Task]:
        """
        获取下一个要执行的任务
        
        进行延迟修剪，跳过已违约的任务。
        
        Args:
            current_time: 当前时间
            
        Returns:
            下一个有效任务，或None
        """
        task, pruned = self.ready_heap.pop_with_pruning(current_time)
        self.stats.deadline_misses += pruned
        return task
    
    def should_preempt(self, new_task: Task, current_time: float) -> bool:
        """
        检查是否应该抢占当前任务
        
        抢占条件：
        1. 启用了抢占
        2. 有当前正在执行的任务
        3. 新任务的截止时间比当前任务早 PREEMPTION_THRESHOLD 以上
        
        Args:
            new_task: 新到达的任务
            current_time: 当前时间
            
        Returns:
            是否应该抢占
        """
        if not self.enable_preemption:
            return False
        
        if self.current_task is None:
            return False
        
        deadline_diff = self.current_task.absolute_deadline - new_task.absolute_deadline
        return deadline_diff > self.PREEMPTION_THRESHOLD
    
    def preempt_current(self, current_time: float) -> Optional[Task]:
        """
        抢占当前任务
        
        将当前任务重新放回ready堆。
        
        Args:
            current_time: 当前时间
            
        Returns:
            被抢占的任务
        """
        if self.current_task is None:
            return None
        
        preempted = self.current_task
        
        # 更新剩余时间
        if self.current_task_start_time is not None:
            elapsed = current_time - self.current_task_start_time
            preempted.remaining_time = max(0, preempted.remaining_time - elapsed)
        
        # 放回ready堆
        self.ready_heap.push(preempted)
        
        self.current_task = None
        self.current_task_start_time = None
        self.stats.preemptions += 1
        
        return preempted
    
    def start_task(self, task: Task, current_time: float):
        """
        开始执行任务
        
        Args:
            task: 要执行的任务
            current_time: 当前时间
        """
        self.current_task = task
        self.current_task_start_time = current_time
        task.start_time = current_time
    
    def complete_task(self, current_time: float) -> Optional[Task]:
        """
        完成当前任务
        
        Args:
            current_time: 当前时间
            
        Returns:
            完成的任务
        """
        if self.current_task is None:
            return None
        
        completed = self.current_task
        completed.completion_time = current_time
        completed.is_completed = True
        completed.remaining_time = 0
        
        # 从STH移除
        slack = completed.final_slack()
        if slack is not None:
            self.local_sth.remove_task(slack, completed.service_time_est)
        
        # 统计
        if completed.is_deadline_missed():
            self.stats.deadline_misses += 1
        else:
            self.stats.completed_on_time += 1
        
        self.current_task = None
        self.current_task_start_time = None
        
        return completed
    
    def get_queue_length(self) -> int:
        """获取待处理任务数"""
        return len(self.ready_heap) + (1 if self.current_task else 0)
    
    def get_load_factor(self, current_time: float) -> float:
        """
        估算当前负载因子
        
        Args:
            current_time: 当前时间
            
        Returns:
            负载因子 (0.0-1.0)
        """
        total_work = self.local_sth.sum_load_us
        # 简单估算：假设每微秒处理1微秒的工作量
        # 实际应该基于服务能力计算
        return min(1.0, total_work / 1000.0)
    
    def get_state_snapshot(self, current_time: float) -> dict:
        """
        获取调度器状态快照
        
        Args:
            current_time: 当前时间
            
        Returns:
            状态字典
        """
        return {
            'node_id': self.node_id,
            'queue_length': self.get_queue_length(),
            'load_factor': self.get_load_factor(current_time),
            'sth': self.local_sth.copy(),
            'has_current_task': self.current_task is not None,
            'stats': self.stats.copy()
        }


@dataclass
class SchedulerStats:
    """调度器统计信息"""
    
    completed_on_time: int = 0
    deadline_misses: int = 0
    early_drops: int = 0
    capacity_drops: int = 0
    preemptions: int = 0
    
    @property
    def total_processed(self) -> int:
        return self.completed_on_time + self.deadline_misses
    
    @property
    def total_dropped(self) -> int:
        return self.early_drops + self.capacity_drops
    
    @property
    def miss_rate(self) -> float:
        total = self.total_processed
        if total == 0:
            return 0.0
        return self.deadline_misses / total
    
    @property
    def on_time_rate(self) -> float:
        total = self.total_processed
        if total == 0:
            return 1.0
        return self.completed_on_time / total
    
    def copy(self) -> 'SchedulerStats':
        return SchedulerStats(
            completed_on_time=self.completed_on_time,
            deadline_misses=self.deadline_misses,
            early_drops=self.early_drops,
            capacity_drops=self.capacity_drops,
            preemptions=self.preemptions
        )
    
    def __repr__(self) -> str:
        return (f"SchedulerStats(on_time={self.completed_on_time}, "
                f"missed={self.deadline_misses}, "
                f"dropped={self.total_dropped}, "
                f"miss_rate={self.miss_rate:.2%})")
