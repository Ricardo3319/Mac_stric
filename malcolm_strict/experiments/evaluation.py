"""
评估模块: 性能指标收集与分析
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from collections import defaultdict
import time
import json

import sys
sys.path.append('..')
from ..core.task import TaskResult


@dataclass
class MetricsSnapshot:
    """指标快照"""
    
    timestamp: float = 0.0
    
    # 延迟指标
    mean_latency: float = 0.0
    median_latency: float = 0.0
    p95_latency: float = 0.0
    p99_latency: float = 0.0
    p999_latency: float = 0.0
    max_latency: float = 0.0
    
    # 违约率
    deadline_miss_rate: float = 0.0
    
    # 吞吐量
    throughput: float = 0.0
    goodput: float = 0.0  # 按时完成的任务
    
    # 负载
    mean_load: float = 0.0
    load_variance: float = 0.0
    
    # 队列
    mean_queue_length: float = 0.0


class MetricsCollector:
    """
    指标收集器
    
    收集和汇总仿真过程中的各种性能指标
    """
    
    def __init__(self, window_size: int = 1000):
        """
        初始化指标收集器
        
        Args:
            window_size: 滑动窗口大小
        """
        self.window_size = window_size
        
        # 原始数据
        self.latencies: List[float] = []
        self.slacks: List[float] = []
        self.deadlines: List[float] = []
        self.results: List[TaskResult] = []
        
        # 时间序列
        self.timestamps: List[float] = []
        self.snapshots: List[MetricsSnapshot] = []
        
        # 按节点统计
        self.node_stats: Dict[int, Dict[str, List[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        
        # 计时
        self.start_time = time.time()
    
    def add_result(self, result: TaskResult, timestamp: float = None):
        """
        添加任务结果
        
        Args:
            result: 任务结果
            timestamp: 时间戳
        """
        self.results.append(result)
        self.latencies.append(result.latency)
        self.slacks.append(result.slack)
        
        if timestamp:
            self.timestamps.append(timestamp)
        
        # 按节点统计
        node_id = result.node_id
        self.node_stats[node_id]['latencies'].append(result.latency)
        self.node_stats[node_id]['slacks'].append(result.slack)
    
    def add_results(self, results: List[TaskResult], timestamp: float = None):
        """批量添加结果"""
        for result in results:
            self.add_result(result, timestamp)
    
    def compute_metrics(self) -> MetricsSnapshot:
        """
        计算当前指标快照
        
        Returns:
            MetricsSnapshot实例
        """
        if not self.latencies:
            return MetricsSnapshot()
        
        latencies = np.array(self.latencies)
        slacks = np.array(self.slacks)
        
        # 基本延迟统计
        snapshot = MetricsSnapshot(
            timestamp=time.time() - self.start_time,
            mean_latency=np.mean(latencies),
            median_latency=np.median(latencies),
            p95_latency=np.percentile(latencies, 95),
            p99_latency=np.percentile(latencies, 99),
            p999_latency=np.percentile(latencies, 99.9) if len(latencies) >= 1000 else np.max(latencies),
            max_latency=np.max(latencies),
        )
        
        # 违约率
        on_time = sum(1 for s in slacks if s >= 0)
        total = len(slacks)
        snapshot.deadline_miss_rate = 1 - (on_time / total) if total > 0 else 0
        
        # 吞吐量
        elapsed = snapshot.timestamp
        if elapsed > 0:
            snapshot.throughput = total / elapsed
            snapshot.goodput = on_time / elapsed
        
        self.snapshots.append(snapshot)
        return snapshot
    
    def compute_window_metrics(self) -> MetricsSnapshot:
        """
        计算滑动窗口内的指标
        
        Returns:
            MetricsSnapshot实例
        """
        if len(self.latencies) < self.window_size:
            return self.compute_metrics()
        
        # 取最近的window_size个样本
        recent_latencies = np.array(self.latencies[-self.window_size:])
        recent_slacks = np.array(self.slacks[-self.window_size:])
        
        snapshot = MetricsSnapshot(
            timestamp=time.time() - self.start_time,
            mean_latency=np.mean(recent_latencies),
            median_latency=np.median(recent_latencies),
            p95_latency=np.percentile(recent_latencies, 95),
            p99_latency=np.percentile(recent_latencies, 99),
            p999_latency=np.percentile(recent_latencies, 99.9),
            max_latency=np.max(recent_latencies),
        )
        
        on_time = sum(1 for s in recent_slacks if s >= 0)
        snapshot.deadline_miss_rate = 1 - (on_time / self.window_size)
        
        return snapshot
    
    def get_node_metrics(self, node_id: int) -> Dict[str, float]:
        """
        获取指定节点的指标
        
        Args:
            node_id: 节点ID
            
        Returns:
            节点指标字典
        """
        stats = self.node_stats[node_id]
        
        if not stats['latencies']:
            return {}
        
        latencies = np.array(stats['latencies'])
        slacks = np.array(stats['slacks'])
        
        return {
            'count': len(latencies),
            'mean_latency': np.mean(latencies),
            'p99_latency': np.percentile(latencies, 99),
            'miss_rate': np.mean(slacks < 0),
        }
    
    def get_summary(self) -> Dict[str, Any]:
        """
        获取完整汇总
        
        Returns:
            汇总字典
        """
        final = self.compute_metrics()
        
        return {
            'total_tasks': len(self.results),
            'on_time_tasks': sum(1 for r in self.results if r.success),
            
            # 延迟指标
            'latency': {
                'mean': final.mean_latency,
                'median': final.median_latency,
                'p95': final.p95_latency,
                'p99': final.p99_latency,
                'p999': final.p999_latency,
                'max': final.max_latency,
            },
            
            # SLO指标
            'deadline_miss_rate': final.deadline_miss_rate,
            
            # 吞吐量
            'throughput': final.throughput,
            'goodput': final.goodput,
            
            # 各节点统计
            'per_node': {
                node_id: self.get_node_metrics(node_id)
                for node_id in self.node_stats
            }
        }
    
    def save(self, path: str):
        """保存结果到文件"""
        summary = self.get_summary()
        summary['latencies_histogram'] = np.histogram(
            self.latencies, bins=50
        )[0].tolist()
        
        with open(path, 'w') as f:
            json.dump(summary, f, indent=2)
    
    def reset(self):
        """重置收集器"""
        self.latencies.clear()
        self.slacks.clear()
        self.deadlines.clear()
        self.results.clear()
        self.timestamps.clear()
        self.snapshots.clear()
        self.node_stats.clear()
        self.start_time = time.time()


class Evaluator:
    """
    实验评估器
    
    对比多个算法的性能
    """
    
    def __init__(self):
        """初始化评估器"""
        self.results: Dict[str, MetricsCollector] = {}
    
    def add_algorithm(self, name: str, collector: MetricsCollector):
        """
        添加算法结果
        
        Args:
            name: 算法名称
            collector: 指标收集器
        """
        self.results[name] = collector
    
    def compare(self) -> Dict[str, Dict[str, float]]:
        """
        对比所有算法
        
        Returns:
            对比结果字典
        """
        comparison = {}
        
        for name, collector in self.results.items():
            summary = collector.get_summary()
            comparison[name] = {
                'mean_latency': summary['latency']['mean'],
                'p99_latency': summary['latency']['p99'],
                'p999_latency': summary['latency']['p999'],
                'miss_rate': summary['deadline_miss_rate'],
                'goodput': summary['goodput'],
            }
        
        return comparison
    
    def rank_by(self, metric: str, ascending: bool = True) -> List[str]:
        """
        按指定指标排名
        
        Args:
            metric: 指标名称
            ascending: 是否升序 (越小越好)
            
        Returns:
            排序后的算法名称列表
        """
        comparison = self.compare()
        
        ranked = sorted(
            comparison.keys(),
            key=lambda x: comparison[x].get(metric, float('inf')),
            reverse=not ascending
        )
        
        return ranked
    
    def print_report(self):
        """打印对比报告"""
        comparison = self.compare()
        
        print("\n" + "="*80)
        print("EXPERIMENT RESULTS COMPARISON")
        print("="*80)
        
        # 表头
        metrics = ['mean_latency', 'p99_latency', 'p999_latency', 'miss_rate', 'goodput']
        header = f"{'Algorithm':<20}" + "".join(f"{m:<15}" for m in metrics)
        print(header)
        print("-"*80)
        
        # 数据行
        for name, data in comparison.items():
            row = f"{name:<20}"
            for metric in metrics:
                value = data.get(metric, 0)
                if 'rate' in metric:
                    row += f"{value*100:>12.2f}%  "
                elif 'latency' in metric:
                    row += f"{value:>12.1f}μs "
                else:
                    row += f"{value:>12.1f}   "
            print(row)
        
        print("="*80)
        
        # 最佳算法
        best_latency = self.rank_by('p99_latency')[0]
        best_miss = self.rank_by('miss_rate')[0]
        
        print(f"\nBest P99 Latency: {best_latency}")
        print(f"Best Miss Rate: {best_miss}")
