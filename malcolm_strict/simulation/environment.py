"""
Malcolm-Strict Environment: 仿真环境

基于SimPy的离散事件仿真环境，实现:
- 多节点机架级调度
- RL智能体交互接口
- 性能指标收集
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple, Callable
from collections import deque
from enum import Enum
import time

try:
    import simpy
    SIMPY_AVAILABLE = True
except ImportError:
    SIMPY_AVAILABLE = False

import sys
sys.path.append('..')
from ..core.task import Task, TaskResult
from ..core.slack_histogram import SlackTimeHistogram
from ..core.heartbeat import HeartbeatPayload, GlobalStateTable
from ..rl.reward import BarrierRewardFunction, BarrierRewardConfig
from .node import MalcolmNode, NodeConfig
from .task_generator import TaskGenerator, WorkloadConfig


class SchedulerType(Enum):
    """调度器类型"""
    MALCOLM_STRICT = "malcolm_strict"
    MALCOLM_ORIGINAL = "malcolm_original"
    JSQ = "jsq"
    POWER_OF_D = "power_of_d"
    RANDOM = "random"


@dataclass
class SimulationConfig:
    """仿真配置"""
    
    # 集群配置
    num_nodes: int = 16
    
    # 节点异构性
    heterogeneous: bool = False
    fast_node_ratio: float = 0.5
    fast_node_speed: float = 1.0
    slow_node_speed: float = 0.2
    
    # 网络配置
    network_rtt: float = 5.0  # 微秒
    heartbeat_interval: float = 50.0  # 微秒
    
    # 仿真配置
    duration: float = 10000.0  # 微秒 (10ms) - 缩短用于快速迭代
    warmup_duration: float = 1000.0  # 微秒 (1ms)
    step_size: float = 10.0  # 微秒 - 增大步长加速仿真
    
    # 调度配置
    scheduler_type: SchedulerType = SchedulerType.MALCOLM_STRICT
    power_of_d: int = 2  # Power-of-d中的d值
    
    # 工作负载
    workload_config: Optional[WorkloadConfig] = None
    
    # 随机种子
    seed: int = 42


class MalcolmStrictEnv:
    """
    Malcolm-Strict仿真环境
    
    实现OpenAI Gym风格的接口，支持与RL智能体交互
    """
    
    def __init__(self, config: Optional[SimulationConfig] = None):
        """
        初始化仿真环境
        
        Args:
            config: 仿真配置
        """
        self.config = config or SimulationConfig()
        self.rng = np.random.RandomState(self.config.seed)
        
        # 创建节点
        self.nodes: List[MalcolmNode] = []
        self._create_nodes()
        
        # 任务生成器
        workload_config = self.config.workload_config or WorkloadConfig()
        self.task_generator = TaskGenerator(workload_config)
        
        # 全局状态
        self.gst = GlobalStateTable(self.config.num_nodes)
        
        # 奖励函数
        self.reward_func = BarrierRewardFunction()
        
        # 仿真状态
        self.current_time = 0.0
        self.is_warmup = True
        self.episode_done = False
        
        # 待调度任务队列
        self.pending_tasks: deque = deque()
        
        # 统计
        self.all_results: List[TaskResult] = []
        self.episode_rewards: List[float] = []
        
        # 动作/状态空间
        self.action_dim = self.config.num_nodes
        self.state_dim = self._calculate_state_dim()
    
    def _create_nodes(self):
        """创建节点"""
        neighbors = list(range(self.config.num_nodes))
        
        for i in range(self.config.num_nodes):
            # 确定节点速度
            if self.config.heterogeneous:
                if i < self.config.num_nodes * self.config.fast_node_ratio:
                    speed = self.config.fast_node_speed
                else:
                    speed = self.config.slow_node_speed
            else:
                speed = 1.0
            
            node_config = NodeConfig(
                node_id=i,
                processing_speed=speed,
                heartbeat_interval=self.config.heartbeat_interval
            )
            
            node = MalcolmNode(
                config=node_config,
                neighbors=[n for n in neighbors if n != i]
            )
            self.nodes.append(node)
    
    def _calculate_state_dim(self) -> int:
        """
        计算状态空间维度
        
        状态构成（符合技术文档设计）:
        - STH特征: 16桶 + 3统计量 = 19维
        - 每节点特征: 6个关键特征 (slack_p10, panic, critical, queue, load, idle)
        - 心跳特征: 每节点7个心跳特征
        - 节点速度: 每节点1个速度值（用于异构感知）
        """
        sth_dim = 16 + 3  # 16桶 + 3个统计量
        node_feature_dim = self.config.num_nodes * 6  # 每节点6个特征
        heartbeat_dim = self.config.num_nodes * 7  # 每节点7个心跳特征
        speed_dim = self.config.num_nodes  # 每节点1个速度值
        return sth_dim + node_feature_dim + heartbeat_dim + speed_dim
    
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """
        重置环境
        
        Args:
            seed: 随机种子
            
        Returns:
            初始状态
        """
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        
        # 重置节点
        for node in self.nodes:
            node.reset()
        
        # 重置任务生成器
        self.task_generator.reset(seed)
        
        # 重置状态
        self.current_time = 0.0
        self.is_warmup = True
        self.episode_done = False
        self.pending_tasks.clear()
        self.all_results.clear()
        self.episode_rewards.clear()
        
        # 预生成一些任务
        self._generate_initial_tasks()
        
        return self._get_state()
    
    def _generate_initial_tasks(self, num_tasks: int = 100):
        """生成初始任务"""
        for task in self.task_generator.generate_stream(num_tasks=num_tasks):
            self.pending_tasks.append(task)
    
    def _get_state(self) -> np.ndarray:
        """
        获取当前状态 - 符合技术文档第3.1节的设计
        
        状态空间设计理念（来自技术文档）：
        - 核心是松弛时间直方图(STH)，捕捉任务紧急程度分布
        - 每节点的关键信息：slack_p10(最紧急任务)、panic状态、负载
        - 心跳信息提供全局视野
        
        Returns:
            状态向量
        """
        # 1. 全局聚合的STH（核心特征，来自文档3.1节）
        aggregated_sth = SlackTimeHistogram()
        for node in self.nodes:
            for i, count in enumerate(node.scheduler.local_sth.buckets):
                aggregated_sth.buckets[i] += count
            aggregated_sth.total_tasks += node.scheduler.local_sth.total_tasks
            aggregated_sth.sum_load_us += node.scheduler.local_sth.sum_load_us
            aggregated_sth.min_slack_us = min(
                aggregated_sth.min_slack_us,
                node.scheduler.local_sth.min_slack_us
            )
        
        # 本地特征: STH 16桶 + 3统计量 = 19维
        local_features = aggregated_sth.to_feature_vector()
        
        # 2. 每节点的关键特征（符合文档3.2节心跳设计）
        # 重点关注：松弛时间分位数、panic状态、负载
        node_features = []
        for node in self.nodes:
            sth = node.scheduler.local_sth
            
            # 核心特征1: slack_p10 (最紧急的10%任务) - 这是CVaR决策的关键
            slack_p10 = sth.get_percentile_slack(10)
            if slack_p10 == float('inf'):
                slack_p10_norm = 1.0  # 节点空闲，最安全
            elif slack_p10 == float('-inf'):
                slack_p10_norm = -1.0  # 严重问题
            else:
                slack_p10_norm = np.tanh(slack_p10 / 100.0)  # 归一化到[-1, 1]
            
            # 核心特征2: panic比例 (已违约任务占比)
            panic_ratio = sth.get_panic_ratio()
            
            # 核心特征3: critical比例 (危险区任务占比)
            critical_ratio = sth.get_critical_ratio()
            
            # 核心特征4: 队列长度和负载
            queue_len = node.scheduler.get_queue_length()
            normalized_queue = min(queue_len / 20.0, 1.0)
            load_factor = node.scheduler.get_load_factor(self.current_time)
            
            # 核心特征5: 是否空闲（用于快速路径选择）
            is_idle = 1.0 if queue_len == 0 and node.scheduler.current_task is None else 0.0
            
            node_features.extend([
                slack_p10_norm,        # 松弛时间P10（核心）
                panic_ratio,           # panic比例（核心）
                critical_ratio,        # 危险区比例
                normalized_queue,      # 队列长度
                load_factor,           # 负载因子
                is_idle                # 空闲标志
            ])
        
        # 3. 心跳信息（全局视野，包含历史趋势）
        heartbeat_features = self.gst.get_state_matrix().flatten()
        
        # 4. 节点速度信息（用于异构感知）
        speed_features = np.array([node.config.processing_speed for node in self.nodes])
        
        return np.concatenate([local_features, np.array(node_features), heartbeat_features, speed_features]).astype(np.float32)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        执行一步仿真
        
        Args:
            action: 动作 (目标节点ID)
            
        Returns:
            (next_state, reward, done, info)
        """
        reward = 0.0
        info = {}
        target_node = action % self.config.num_nodes
        
        # ========== 基于松弛时间的风险感知奖励塑形 ==========
        # 符合技术文档第4章的设计：关注尾部风险，而非简单的负载均衡
        node = self.nodes[target_node]
        
        # 获取目标节点的松弛时间分布信息
        slack_p10 = node.scheduler.local_sth.get_percentile_slack(10)  # 最紧急10%任务
        panic_ratio = node.scheduler.local_sth.get_panic_ratio()  # 已违约任务比例
        queue_len = node.scheduler.get_queue_length()
        
        # 基于松弛时间的风险感知即时奖励（符合文档CVaR设计理念）
        immediate_reward = 0.0
        
        # 1. 惩罚选择有PANIC（已违约任务）的节点
        if panic_ratio > 0:
            immediate_reward -= 2.0 * panic_ratio
        
        # 2. 基于slack_p10判断风险：越大越安全
        if slack_p10 != float('inf') and slack_p10 != float('-inf'):
            # 正slack_p10表示节点有余量，负值表示危险
            if slack_p10 < 0:
                # 节点处于危险状态，强惩罚
                immediate_reward -= 1.0
            elif slack_p10 > 50:  # 50μs以上认为安全
                immediate_reward += 0.5
            elif slack_p10 > 20:  # 20-50μs 适中
                immediate_reward += 0.2
        
        # 3. 空闲节点小幅奖励
        if queue_len == 0:
            immediate_reward += 0.3
        
        # 1. 如果有待调度任务，分配到指定节点
        if self.pending_tasks:
            task = self.pending_tasks.popleft()
            # 更新任务的到达时间为当前环境时间（同步时间线）
            task.arrival_time = self.current_time
            # 使用工作负载配置中的 deadline_factor
            deadline_factor = self.task_generator.config.deadline_factor
            task.absolute_deadline = self.current_time + deadline_factor * task.service_time_est
            
            # 模拟网络传输延迟（符合文档第3.2节RDMA设计）
            network_delay = self.config.network_rtt if hasattr(self.config, 'network_rtt') else 5.0
            task.arrival_time += network_delay  # 任务实际到达目标节点的时间
            
            self.nodes[target_node].receive_task(task)
            
            # 记录任务的预计松弛时间，用于后续奖励计算
            estimated_slack = task.absolute_deadline - (task.arrival_time + task.service_time_est)
            info['estimated_slack'] = estimated_slack
        
        # 2. 推进仿真时间
        self.current_time += self.config.step_size
        
        # 3. 所有节点执行一步
        step_results = []
        for node in self.nodes:
            results = node.step(self.current_time, self.config.step_size)
            step_results.extend(results)
            
            # 同步心跳（模拟RDMA广播，包含网络延迟）
            # 符合技术文档第3.2节的设计
            if self.current_time - node.last_heartbeat_time >= self.config.heartbeat_interval:
                payload = node._send_heartbeat(self.current_time)
                
                # 心跳到达本地GST（瞬时）
                self.gst.update(payload, self.current_time)
                
                # 心跳广播给其他节点（考虑网络延迟导致的信息陈旧性）
                # 其他节点收到的是稍微过时的信息
                network_rtt = self.config.network_rtt if hasattr(self.config, 'network_rtt') else 5.0
                delayed_timestamp = self.current_time - network_rtt  # 信息是网络延迟之前的
                for other_node in self.nodes:
                    if other_node.node_id != node.node_id:
                        other_node.receive_heartbeat(payload, delayed_timestamp)
        
        # 4. 计算奖励 - 使用技术文档第4章的障碍奖励函数
        # 障碍奖励是核心，即时奖励只是辅助塑形
        for result in step_results:
            # 障碍奖励函数：基于延迟和截止时间
            deadline_slack_time = result.task.absolute_deadline - result.task.arrival_time
            r = self.reward_func(result.latency, deadline_slack_time)
            reward += r
            
            if not self.is_warmup:
                self.all_results.append(result)
        
        # 将即时奖励加入总奖励（权重较小，避免淹没障碍奖励的梯度信号）
        reward += immediate_reward  # 不再放大10倍
        
        self.episode_rewards.append(reward)
        
        # 5. 生成新任务 (按到达率)
        # 到达率: arrival_rate (req/s) -> arrival_rate / 1e6 (req/μs)
        # 每步期望任务数: arrival_rate / 1e6 * step_size
        arrival_rate_us = self.task_generator.config.arrival_rate / 1e6
        expected_tasks = arrival_rate_us * self.config.step_size
        
        # 使用泊松分布生成任务数量
        num_new_tasks = self.rng.poisson(expected_tasks)
        for _ in range(num_new_tasks):
            try:
                task = next(self.task_generator.generate_stream(num_tasks=1))
                self.pending_tasks.append(task)
            except StopIteration:
                break
        
        # 6. 检查warmup结束
        if self.is_warmup and self.current_time >= self.config.warmup_duration:
            self.is_warmup = False
            # 清除warmup期间的结果
            self.all_results.clear()
        
        # 7. 检查仿真结束
        if self.current_time >= self.config.duration:
            self.episode_done = True
        
        # 8. 收集info
        info = {
            'current_time': self.current_time,
            'is_warmup': self.is_warmup,
            'completed_tasks': len(step_results),
            'pending_tasks': len(self.pending_tasks),
        }
        
        next_state = self._get_state()
        
        return next_state, reward, self.episode_done, info
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        获取性能指标
        
        Returns:
            指标字典
        """
        if not self.all_results:
            return {}
        
        latencies = [r.latency for r in self.all_results]
        slacks = [r.slack for r in self.all_results]
        
        on_time = sum(1 for r in self.all_results if r.success)
        total = len(self.all_results)
        
        return {
            'total_tasks': total,
            'on_time_tasks': on_time,
            'deadline_miss_rate': 1 - (on_time / total) if total > 0 else 0,
            
            'mean_latency': np.mean(latencies),
            'median_latency': np.median(latencies),
            'p95_latency': np.percentile(latencies, 95),
            'p99_latency': np.percentile(latencies, 99),
            'p999_latency': np.percentile(latencies, 99.9) if len(latencies) >= 1000 else np.max(latencies),
            'max_latency': np.max(latencies),
            
            'mean_slack': np.mean(slacks),
            'min_slack': np.min(slacks),
            
            'total_reward': sum(self.episode_rewards),
            'mean_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0,
        }
    
    def get_node_stats(self) -> List[Dict[str, Any]]:
        """获取各节点统计"""
        return [node.get_stats() for node in self.nodes]
    
    def render(self, mode: str = 'text'):
        """渲染环境状态"""
        if mode == 'text':
            print(f"\n=== Time: {self.current_time:.0f}μs ===")
            print(f"Pending tasks: {len(self.pending_tasks)}")
            print(f"Total completed: {len(self.all_results)}")
            
            metrics = self.get_metrics()
            if metrics:
                print(f"Miss rate: {metrics['deadline_miss_rate']:.2%}")
                print(f"P99 latency: {metrics['p99_latency']:.1f}μs")
            
            print("\nNode status:")
            for node in self.nodes:
                stats = node.get_stats()
                print(f"  Node {node.node_id}: "
                      f"queue={node.scheduler.get_queue_length()}, "
                      f"completed={stats['total_completed']}, "
                      f"miss={stats['miss_rate']:.2%}")


def create_env(
    num_nodes: int = 16,
    workload: str = 'heavy_tail',
    scheduler: str = 'malcolm_strict',
    duration_sec: float = 1.0,
    **kwargs
) -> MalcolmStrictEnv:
    """
    创建仿真环境的便捷函数
    
    Args:
        num_nodes: 节点数
        workload: 工作负载类型 ('light_tail', 'heavy_tail', 'killer_microsecond')
        scheduler: 调度器类型
        duration_sec: 仿真时长(秒)
        **kwargs: 其他配置
        
    Returns:
        仿真环境实例
    """
    from .task_generator import WorkloadPresets
    
    # 选择工作负载
    if workload == 'light_tail':
        workload_config = WorkloadPresets.light_tail()
    elif workload == 'heavy_tail':
        workload_config = WorkloadPresets.heavy_tail()
    elif workload == 'killer_microsecond':
        workload_config = WorkloadPresets.killer_microsecond()
    else:
        workload_config = WorkloadConfig()
    
    # 选择调度器
    scheduler_type = SchedulerType(scheduler)
    
    config = SimulationConfig(
        num_nodes=num_nodes,
        scheduler_type=scheduler_type,
        workload_config=workload_config,
        duration=duration_sec * 1e6,  # 转换为微秒
        **kwargs
    )
    
    return MalcolmStrictEnv(config)
