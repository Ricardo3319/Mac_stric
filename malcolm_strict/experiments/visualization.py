"""
可视化模块: 实验结果可视化
"""

import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

# 延迟导入matplotlib，避免无GUI环境报错
def _get_pyplot():
    import matplotlib.pyplot as plt
    return plt


def plot_latency_cdf(
    latencies: Dict[str, np.ndarray],
    title: str = "Latency CDF Comparison",
    save_path: Optional[str] = None
):
    """
    绘制延迟CDF对比图
    
    Args:
        latencies: 算法名称 -> 延迟数组
        title: 图标题
        save_path: 保存路径
    """
    plt = _get_pyplot()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.tab10.colors
    
    for i, (name, data) in enumerate(latencies.items()):
        sorted_data = np.sort(data)
        cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        ax.plot(sorted_data, cdf, label=name, color=colors[i % len(colors)])
    
    ax.set_xlabel('Latency (μs)', fontsize=12)
    ax.set_ylabel('CDF', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')
    
    # 标记关键分位点
    for p in [0.95, 0.99, 0.999]:
        ax.axhline(y=p, color='gray', linestyle='--', alpha=0.5)
        ax.text(ax.get_xlim()[1], p, f'P{int(p*100)}', ha='right', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_tail_latency_vs_load(
    results: Dict[str, Dict[float, float]],
    percentile: float = 99.0,
    title: str = None,
    save_path: Optional[str] = None
):
    """
    绘制尾延迟 vs 系统负载图
    
    Args:
        results: 算法名称 -> {负载: 延迟}
        percentile: 分位数
        title: 图标题
        save_path: 保存路径
    """
    plt = _get_pyplot()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.tab10.colors
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']
    
    for i, (name, data) in enumerate(results.items()):
        loads = sorted(data.keys())
        latencies = [data[l] for l in loads]
        
        ax.plot(
            loads, latencies,
            label=name,
            color=colors[i % len(colors)],
            marker=markers[i % len(markers)],
            markersize=8,
            linewidth=2
        )
    
    ax.set_xlabel('System Load (ρ)', fontsize=12)
    ax.set_ylabel(f'P{percentile:.0f} Latency (μs)', fontsize=12)
    ax.set_title(title or f'P{percentile:.0f} Tail Latency vs System Load', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_miss_rate_vs_alpha(
    results: Dict[str, Dict[float, float]],
    title: str = "Deadline Miss Rate vs Heavy-tailedness (α)",
    save_path: Optional[str] = None
):
    """
    绘制违约率 vs 重尾程度图
    
    Args:
        results: 算法名称 -> {α值: 违约率}
        title: 图标题
        save_path: 保存路径
    """
    plt = _get_pyplot()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.tab10.colors
    markers = ['o', 's', '^', 'D', 'v']
    
    for i, (name, data) in enumerate(results.items()):
        alphas = sorted(data.keys(), reverse=True)  # α从大到小 (尾部从轻到重)
        miss_rates = [data[a] * 100 for a in alphas]  # 转百分比
        
        ax.plot(
            alphas, miss_rates,
            label=name,
            color=colors[i % len(colors)],
            marker=markers[i % len(markers)],
            markersize=8,
            linewidth=2
        )
    
    ax.set_xlabel('Pareto Shape Parameter (α)', fontsize=12)
    ax.set_ylabel('Deadline Miss Rate (%)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 标记关键区域
    ax.axvline(x=2.0, color='red', linestyle='--', alpha=0.5, label='Var=∞ threshold')
    ax.axvline(x=1.0, color='darkred', linestyle='--', alpha=0.5, label='Mean=∞ threshold')
    
    # 反转x轴 (α越小尾部越重)
    ax.invert_xaxis()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_comparison(
    metrics: Dict[str, Dict[str, float]],
    metric_names: List[str] = None,
    title: str = "Algorithm Comparison",
    save_path: Optional[str] = None
):
    """
    绘制算法对比条形图
    
    Args:
        metrics: 算法名称 -> {指标: 值}
        metric_names: 要显示的指标列表
        title: 图标题
        save_path: 保存路径
    """
    plt = _get_pyplot()
    
    if metric_names is None:
        metric_names = ['mean_latency', 'p99_latency', 'miss_rate']
    
    algorithms = list(metrics.keys())
    n_algorithms = len(algorithms)
    n_metrics = len(metric_names)
    
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6))
    
    if n_metrics == 1:
        axes = [axes]
    
    colors = plt.cm.tab10.colors
    
    for i, metric in enumerate(metric_names):
        ax = axes[i]
        
        values = [metrics[alg].get(metric, 0) for alg in algorithms]
        
        # 如果是比率，转换为百分比
        if 'rate' in metric:
            values = [v * 100 for v in values]
            ylabel = f'{metric} (%)'
        elif 'latency' in metric:
            ylabel = f'{metric} (μs)'
        else:
            ylabel = metric
        
        bars = ax.bar(
            range(n_algorithms),
            values,
            color=[colors[j % len(colors)] for j in range(n_algorithms)]
        )
        
        ax.set_xticks(range(n_algorithms))
        ax.set_xticklabels(algorithms, rotation=45, ha='right')
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(metric, fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        
        # 在条形上显示数值
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(
                f'{val:.1f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=9
            )
    
    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_training_curve(
    rewards: List[float],
    window: int = 100,
    title: str = "Training Progress",
    save_path: Optional[str] = None
):
    """
    绘制训练曲线
    
    Args:
        rewards: 奖励列表
        window: 滑动平均窗口
        title: 图标题
        save_path: 保存路径
    """
    plt = _get_pyplot()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # 原始数据
    ax.plot(rewards, alpha=0.3, label='Raw rewards')
    
    # 滑动平均
    if len(rewards) >= window:
        smoothed = np.convolve(
            rewards,
            np.ones(window) / window,
            mode='valid'
        )
        ax.plot(
            range(window - 1, len(rewards)),
            smoothed,
            linewidth=2,
            label=f'Smoothed (window={window})'
        )
    
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_results(
    collector,
    title: str = "Experiment Results",
    save_path: Optional[str] = None
):
    """
    综合绘制实验结果
    
    Args:
        collector: MetricsCollector实例
        title: 图标题
        save_path: 保存路径
    """
    plt = _get_pyplot()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    latencies = np.array(collector.latencies)
    slacks = np.array(collector.slacks)
    
    # 1. 延迟直方图
    ax = axes[0, 0]
    ax.hist(latencies, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(np.mean(latencies), color='red', linestyle='--', label=f'Mean: {np.mean(latencies):.1f}μs')
    ax.axvline(np.percentile(latencies, 99), color='orange', linestyle='--', label=f'P99: {np.percentile(latencies, 99):.1f}μs')
    ax.set_xlabel('Latency (μs)')
    ax.set_ylabel('Count')
    ax.set_title('Latency Distribution')
    ax.legend()
    ax.set_xscale('log')
    
    # 2. 延迟CDF
    ax = axes[0, 1]
    sorted_lat = np.sort(latencies)
    cdf = np.arange(1, len(sorted_lat) + 1) / len(sorted_lat)
    ax.plot(sorted_lat, cdf)
    ax.set_xlabel('Latency (μs)')
    ax.set_ylabel('CDF')
    ax.set_title('Latency CDF')
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')
    for p in [0.9, 0.95, 0.99, 0.999]:
        ax.axhline(y=p, color='gray', linestyle='--', alpha=0.5)
    
    # 3. 松弛时间分布
    ax = axes[1, 0]
    colors = ['red' if s < 0 else 'green' for s in slacks]
    ax.hist([slacks[slacks >= 0], slacks[slacks < 0]], 
            bins=50, stacked=True, 
            label=['On-time', 'Missed'],
            color=['green', 'red'],
            alpha=0.7)
    ax.axvline(0, color='black', linestyle='-', linewidth=2)
    ax.set_xlabel('Slack Time (μs)')
    ax.set_ylabel('Count')
    ax.set_title('Slack Time Distribution')
    ax.legend()
    
    # 4. 汇总统计
    ax = axes[1, 1]
    ax.axis('off')
    
    summary = collector.get_summary()
    
    stats_text = f"""
    SUMMARY STATISTICS
    ==================
    
    Total Tasks: {summary['total_tasks']:,}
    On-time Tasks: {summary['on_time_tasks']:,}
    
    Deadline Miss Rate: {summary['deadline_miss_rate']*100:.2f}%
    
    Latency Statistics (μs):
      Mean:   {summary['latency']['mean']:.1f}
      Median: {summary['latency']['median']:.1f}
      P95:    {summary['latency']['p95']:.1f}
      P99:    {summary['latency']['p99']:.1f}
      P99.9:  {summary['latency']['p999']:.1f}
      Max:    {summary['latency']['max']:.1f}
    
    Throughput: {summary['throughput']:.0f} tasks/s
    Goodput:    {summary['goodput']:.0f} tasks/s
    """
    
    ax.text(0.1, 0.9, stats_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()
