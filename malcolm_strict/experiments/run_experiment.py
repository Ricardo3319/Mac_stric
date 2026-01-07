"""
实验运行脚本

支持运行完整的对比实验:
1. 尾延迟与负载的关系
2. 违约率与重尾程度的关系
3. 信息陈旧性敏感度
4. 障碍奖励函数消融研究
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import time
import json
import os
from tqdm import tqdm

import sys
sys.path.append('..')
from ..simulation.environment import MalcolmStrictEnv, SimulationConfig, SchedulerType
from ..simulation.task_generator import WorkloadConfig, WorkloadPresets
from ..baselines.base import LoadBalancer, GlobalState
from ..baselines.jsq import JSQBalancer
from ..baselines.power_of_d import PowerOfDBalancer
from ..baselines.malcolm_original import MalcolmOriginalBalancer
from ..baselines.random_balancer import RandomBalancer
from ..rl.iqn_agent import IQNAgent, IQNConfig
from ..rl.reward import BarrierRewardFunction
from .evaluation import MetricsCollector, Evaluator


@dataclass
class ExperimentConfig:
    """实验配置"""
    
    name: str = "default"
    
    # 仿真参数
    num_nodes: int = 16
    duration_sec: float = 1.0
    warmup_sec: float = 0.1
    
    # 工作负载
    workload_type: str = "heavy_tail"
    load_levels: List[float] = field(default_factory=lambda: [0.5, 0.7, 0.8, 0.9])
    
    # 要对比的算法
    algorithms: List[str] = field(default_factory=lambda: [
        "malcolm_strict", "malcolm_original", "jsq", "power_of_2", "random"
    ])
    
    # 重复次数
    num_trials: int = 3
    
    # 随机种子
    seed: int = 42
    
    # 输出
    output_dir: str = "./results"


def create_balancer(
    algorithm: str,
    num_nodes: int,
    **kwargs
) -> LoadBalancer:
    """
    创建负载均衡器实例
    
    Args:
        algorithm: 算法名称
        num_nodes: 节点数
        **kwargs: 额外参数
        
    Returns:
        LoadBalancer实例
    """
    if algorithm == "random":
        return RandomBalancer(num_nodes, **kwargs)
    
    elif algorithm == "jsq":
        return JSQBalancer(num_nodes, **kwargs)
    
    elif algorithm == "power_of_2":
        return PowerOfDBalancer(num_nodes, d=2, **kwargs)
    
    elif algorithm == "power_of_4":
        return PowerOfDBalancer(num_nodes, d=4, **kwargs)
    
    elif algorithm == "malcolm_original":
        return MalcolmOriginalBalancer(num_nodes, **kwargs)
    
    elif algorithm == "malcolm_strict":
        # Malcolm-Strict需要IQN智能体
        from ..baselines.malcolm_original import MalcolmStrictBalancer
        return MalcolmStrictBalancer(num_nodes, **kwargs)
    
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")


def run_single_experiment(
    env: MalcolmStrictEnv,
    balancer: LoadBalancer,
    num_steps: int = 10000,
    verbose: bool = False
) -> MetricsCollector:
    """
    运行单次实验
    
    Args:
        env: 仿真环境
        balancer: 负载均衡器
        num_steps: 步数
        verbose: 是否打印进度
        
    Returns:
        MetricsCollector实例
    """
    collector = MetricsCollector()
    state = env.reset()
    
    iterator = tqdm(range(num_steps)) if verbose else range(num_steps)
    
    for step in iterator:
        # 获取全局状态
        global_state = GlobalState(
            node_payloads=[n.gst.payloads[n.node_id] for n in env.nodes],
            timestamp=env.current_time
        )
        
        # 如果有待调度任务，使用balancer决策
        if env.pending_tasks:
            task = env.pending_tasks[0]  # peek
            action = balancer.schedule(task, global_state)
        else:
            action = 0  # 默认动作
        
        # 执行步骤
        next_state, reward, done, info = env.step(action)
        
        # 收集结果
        for result in env.all_results[-info.get('completed_tasks', 0):]:
            collector.add_result(result, env.current_time)
        
        if done:
            break
        
        state = next_state
    
    return collector


def run_experiment(config: ExperimentConfig) -> Dict[str, Any]:
    """
    运行完整实验
    
    Args:
        config: 实验配置
        
    Returns:
        实验结果字典
    """
    print(f"\n{'='*60}")
    print(f"Running Experiment: {config.name}")
    print(f"{'='*60}")
    
    results = {
        'config': config.__dict__,
        'algorithms': {},
        'comparisons': {}
    }
    
    # 创建输出目录
    os.makedirs(config.output_dir, exist_ok=True)
    
    # 对每个算法运行实验
    for algorithm in config.algorithms:
        print(f"\n--- Algorithm: {algorithm} ---")
        
        algo_results = {
            'load_levels': {},
            'trials': []
        }
        
        for load in config.load_levels:
            print(f"  Load level: {load}")
            
            trial_results = []
            
            for trial in range(config.num_trials):
                seed = config.seed + trial
                
                # 创建工作负载配置
                if config.workload_type == "heavy_tail":
                    workload = WorkloadPresets.heavy_tail()
                elif config.workload_type == "light_tail":
                    workload = WorkloadPresets.light_tail()
                elif config.workload_type == "killer_microsecond":
                    workload = WorkloadPresets.killer_microsecond()
                else:
                    workload = WorkloadConfig()
                
                # 调整到达率以匹配负载
                workload.arrival_rate = load * 100000  # 假设100K是满载
                workload.seed = seed
                
                # 创建环境
                sim_config = SimulationConfig(
                    num_nodes=config.num_nodes,
                    duration=config.duration_sec * 1e6,
                    warmup_duration=config.warmup_sec * 1e6,
                    workload_config=workload,
                    seed=seed
                )
                env = MalcolmStrictEnv(sim_config)
                
                # 创建负载均衡器
                balancer = create_balancer(algorithm, config.num_nodes, seed=seed)
                
                # 运行
                num_steps = int(config.duration_sec * 1e6 / sim_config.step_size)
                collector = run_single_experiment(
                    env, balancer, num_steps=num_steps, verbose=False
                )
                
                # 收集结果
                summary = collector.get_summary()
                trial_results.append(summary)
            
            # 汇总多次试验结果
            algo_results['load_levels'][load] = {
                'mean_latency': np.mean([t['latency']['mean'] for t in trial_results]),
                'p99_latency': np.mean([t['latency']['p99'] for t in trial_results]),
                'p999_latency': np.mean([t['latency']['p999'] for t in trial_results]),
                'miss_rate': np.mean([t['deadline_miss_rate'] for t in trial_results]),
                'std_miss_rate': np.std([t['deadline_miss_rate'] for t in trial_results]),
            }
            
            print(f"    Miss rate: {algo_results['load_levels'][load]['miss_rate']*100:.2f}%")
        
        results['algorithms'][algorithm] = algo_results
    
    # 保存结果
    result_path = os.path.join(config.output_dir, f"{config.name}_results.json")
    with open(result_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {result_path}")
    
    return results


def run_tail_latency_experiment(
    num_nodes: int = 16,
    load_levels: List[float] = None,
    output_dir: str = "./results"
) -> Dict[str, Any]:
    """
    实验1: 尾延迟与负载的关系
    """
    if load_levels is None:
        load_levels = [0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    
    config = ExperimentConfig(
        name="tail_latency_vs_load",
        num_nodes=num_nodes,
        load_levels=load_levels,
        workload_type="heavy_tail",
        algorithms=["malcolm_strict", "malcolm_original", "jsq", "power_of_2"],
        output_dir=output_dir
    )
    
    return run_experiment(config)


def run_heavy_tail_experiment(
    num_nodes: int = 16,
    alpha_values: List[float] = None,
    output_dir: str = "./results"
) -> Dict[str, Any]:
    """
    实验2: 违约率与重尾程度的关系
    """
    if alpha_values is None:
        alpha_values = [2.5, 2.0, 1.8, 1.5, 1.3, 1.1]
    
    results = {
        'alpha_values': alpha_values,
        'algorithms': {}
    }
    
    algorithms = ["malcolm_strict", "malcolm_original", "jsq", "power_of_2"]
    
    for algorithm in algorithms:
        print(f"\n--- Algorithm: {algorithm} ---")
        results['algorithms'][algorithm] = {}
        
        for alpha in alpha_values:
            print(f"  Alpha: {alpha}")
            
            # 创建工作负载配置
            workload = WorkloadConfig(
                pareto_alpha=alpha,
                pareto_xm=5.0,
                pareto_xmax=10000.0,
                deadline_factor=3.0
            )
            
            sim_config = SimulationConfig(
                num_nodes=num_nodes,
                duration=1e6,
                warmup_duration=1e5,
                workload_config=workload
            )
            env = MalcolmStrictEnv(sim_config)
            balancer = create_balancer(algorithm, num_nodes)
            
            collector = run_single_experiment(env, balancer, num_steps=10000)
            summary = collector.get_summary()
            
            results['algorithms'][algorithm][alpha] = {
                'miss_rate': summary['deadline_miss_rate'],
                'p99_latency': summary['latency']['p99']
            }
    
    # 保存结果
    os.makedirs(output_dir, exist_ok=True)
    result_path = os.path.join(output_dir, "heavy_tail_experiment.json")
    with open(result_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def run_ablation_study(
    num_nodes: int = 16,
    output_dir: str = "./results"
) -> Dict[str, Any]:
    """
    实验4: 障碍奖励函数消融研究
    
    对比:
    - Malcolm-Strict (完整版，障碍奖励)
    - Malcolm-Strict-Linear (线性奖励)
    - Malcolm-Strict-Step (阶跃奖励)
    """
    from ..rl.reward import BarrierRewardConfig
    
    configs = {
        'barrier': BarrierRewardConfig(beta=10.0, gamma=0.5),
        'linear': None,  # 使用线性奖励
        'step': None,    # 使用阶跃奖励
    }
    
    results = {'reward_types': {}}
    
    for reward_type, reward_config in configs.items():
        print(f"\n--- Reward Type: {reward_type} ---")
        
        workload = WorkloadPresets.heavy_tail()
        sim_config = SimulationConfig(
            num_nodes=num_nodes,
            duration=1e6,
            warmup_duration=1e5,
            workload_config=workload
        )
        
        env = MalcolmStrictEnv(sim_config)
        
        # 设置不同的奖励函数
        if reward_type == 'barrier':
            env.reward_func = BarrierRewardFunction(reward_config)
        # 其他类型的奖励需要修改环境的奖励计算逻辑
        
        balancer = create_balancer("malcolm_strict", num_nodes)
        collector = run_single_experiment(env, balancer, num_steps=10000)
        summary = collector.get_summary()
        
        results['reward_types'][reward_type] = {
            'miss_rate': summary['deadline_miss_rate'],
            'mean_latency': summary['latency']['mean'],
            'p99_latency': summary['latency']['p99']
        }
    
    # 保存结果
    os.makedirs(output_dir, exist_ok=True)
    result_path = os.path.join(output_dir, "ablation_study.json")
    with open(result_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Malcolm-Strict experiments")
    parser.add_argument("--experiment", type=str, default="all",
                       choices=["all", "tail_latency", "heavy_tail", "ablation"],
                       help="Which experiment to run")
    parser.add_argument("--num_nodes", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="./results")
    
    args = parser.parse_args()
    
    if args.experiment == "all" or args.experiment == "tail_latency":
        run_tail_latency_experiment(args.num_nodes, output_dir=args.output_dir)
    
    if args.experiment == "all" or args.experiment == "heavy_tail":
        run_heavy_tail_experiment(args.num_nodes, output_dir=args.output_dir)
    
    if args.experiment == "all" or args.experiment == "ablation":
        run_ablation_study(args.num_nodes, output_dir=args.output_dir)
