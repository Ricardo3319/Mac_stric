#!/usr/bin/env python
"""
公平对比测试脚本

问题诊断:
1. 原版 Malcolm 是 MARL 系统，需要训练，不能直接用随机初始化的网络
2. Malcolm-Strict 之前用了错误的 deadline_factor (硬编码 5.0)
3. 对比测试应该使用相同的环境参数

本脚本进行两种对比:
1. 启发式算法对比 (无需训练): JSQ, Power-of-d, Random
2. RL 算法对比 (需要训练): Malcolm-Strict 

对于 Malcolm 原版，由于需要纳什均衡训练，我们暂时用其启发式变体代替。
"""

import argparse
import numpy as np
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from malcolm_strict.utils.config import get_preset_config
from malcolm_strict.simulation.environment import MalcolmStrictEnv, SimulationConfig
from malcolm_strict.simulation.task_generator import WorkloadConfig as SimWorkloadConfig
from malcolm_strict.simulation.task_generator import ServiceDistribution
from malcolm_strict.baselines.base import GlobalState
from malcolm_strict.baselines.jsq import JSQBalancer
from malcolm_strict.baselines.power_of_d import PowerOfDBalancer
from malcolm_strict.baselines.random_balancer import RandomBalancer
from malcolm_strict.core.task import Task


def create_environment(config, seed=42):
    """创建仿真环境"""
    sim_workload = SimWorkloadConfig(
        arrival_rate=config.workload.arrival_rate,
        service_dist=ServiceDistribution.BOUNDED_PARETO,
        pareto_alpha=config.workload.service_time_alpha,
        pareto_xm=config.workload.service_time_min_us,
        pareto_xmax=config.workload.service_time_max_us,
        deadline_factor=config.workload.deadline_factor
    )
    
    sim_config = SimulationConfig(
        num_nodes=config.environment.num_nodes,
        workload_config=sim_workload,
        seed=seed
    )
    
    return MalcolmStrictEnv(config=sim_config)


def run_baseline_episode(env, balancer, seed=None):
    """运行一个基线算法回合"""
    env.reset(seed=seed)
    done = False
    
    while not done:
        global_state = GlobalState(
            node_payloads=env.gst.get_all(),
            timestamp=env.current_time
        )
        
        dummy_task = Task(
            arrival_time=env.current_time,
            service_time_est=100.0,
            absolute_deadline=env.current_time + 300.0
        )
        
        action = balancer.schedule(dummy_task, global_state)
        _, reward, done, info = env.step(action)
    
    latencies = []
    violations = 0
    
    if hasattr(env, 'all_results'):
        for r in env.all_results:
            latencies.append(r.latency)
            deadline_slack = r.task.absolute_deadline - r.task.arrival_time
            if r.latency > deadline_slack:
                violations += 1
    
    return latencies, violations


def run_rl_episode(env, agent, device, seed=None):
    """运行一个 RL 智能体回合"""
    state = env.reset(seed=seed)
    done = False
    
    while not done:
        # 使用 CVaR 风险感知策略（符合技术文档第4.4节设计）
        # CVaR_α 关注最差α比例情况的期望回报，是尾延迟优化的核心
        action = agent.select_action(state, risk_averse=True)
        next_state, reward, done, info = env.step(action)
        state = next_state
    
    latencies = []
    violations = 0
    
    if hasattr(env, 'all_results'):
        for r in env.all_results:
            latencies.append(r.latency)
            deadline_slack = r.task.absolute_deadline - r.task.arrival_time
            if r.latency > deadline_slack:
                violations += 1
    
    return latencies, violations


def main():
    parser = argparse.ArgumentParser(description='公平对比测试')
    parser.add_argument('--preset', type=str, default='quick',
                        choices=['small', 'medium', 'extreme', 'debug', 'quick'])
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Malcolm-Strict 模型检查点（默认自动查找对应 preset 的最佳模型）')
    parser.add_argument('--episodes', type=int, default=5, help='评估回合数')
    args = parser.parse_args()
    
    print("=" * 80)
    print("Malcolm-Strict 公平对比测试")
    print("=" * 80)
    
    # 加载配置
    config = get_preset_config(args.preset)
    print(f"\n配置信息:")
    print(f"  Preset: {args.preset}")
    print(f"  节点数: {config.environment.num_nodes}")
    print(f"  到达率: {config.workload.arrival_rate} req/s")
    print(f"  Pareto α: {config.workload.service_time_alpha}")
    print(f"  Deadline Factor: {config.workload.deadline_factor}")
    
    # 创建环境
    env = create_environment(config)
    
    # 定义基线算法
    num_nodes = config.environment.num_nodes
    baselines = {
        'JSQ (Ideal)': JSQBalancer(num_nodes, enable_realistic_delays=False),
        'JSQ (5μs Delay)': JSQBalancer(num_nodes, probe_delay_us=5.0, 
                                        enable_realistic_delays=True),
        'Power-of-2': PowerOfDBalancer(num_nodes, d=2, enable_realistic_delays=False),
        'Power-of-4': PowerOfDBalancer(num_nodes, d=4, enable_realistic_delays=False),
        'Random': RandomBalancer(num_nodes)
    }
    
    print(f"\n运行 {args.episodes} 个回合的评估...")
    print(f"使用固定随机种子确保公平对比\n")
    
    # 生成固定的种子序列
    base_seed = 42
    seeds = [base_seed + i * 100 for i in range(args.episodes)]
    
    # 评估基线算法
    results = {}
    for name, balancer in baselines.items():
        print(f"  评估 {name}...")
        all_latencies = []
        all_violations = 0
        
        for ep_idx in range(args.episodes):
            latencies, violations = run_baseline_episode(env, balancer, seed=seeds[ep_idx])
            all_latencies.extend(latencies)
            all_violations += violations
        
        total = len(all_latencies)
        if total > 0:
            results[name] = {
                'avg': np.mean(all_latencies),
                'p50': np.percentile(all_latencies, 50),
                'p99': np.percentile(all_latencies, 99),
                'p999': np.percentile(all_latencies, 99.9),
                'violation_rate': all_violations / total,
                'total_tasks': total
            }
        else:
            results[name] = {'avg': 0, 'p50': 0, 'p99': 0, 'p999': 0, 
                            'violation_rate': 0, 'total_tasks': 0}
    
    # 评估 Malcolm-Strict (如果有检查点)
    # 自动查找对应 preset 的检查点
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
    else:
        # 优先查找：1. 最新训练的 quick_best.pt  2. preset 专属模型  3. 通用 best_model.pt
        quick_checkpoint = Path("checkpoints/best_model/quick_best.pt")
        preset_checkpoint = Path(f"checkpoints/best_model/{args.preset}_best.pt")
        general_checkpoint = Path("checkpoints/best_model.pt")
        
        if quick_checkpoint.exists():
            # 优先使用最新训练的 quick 模型（状态维度已更新）
            checkpoint_path = quick_checkpoint
            print(f"  使用最新训练的检查点: {checkpoint_path}")
        elif preset_checkpoint.exists():
            checkpoint_path = preset_checkpoint
            print(f"  使用 {args.preset} 专属检查点: {checkpoint_path}")
        elif general_checkpoint.exists():
            checkpoint_path = general_checkpoint
            print(f"  使用通用检查点: {checkpoint_path}")
        else:
            checkpoint_path = None
            
    if checkpoint_path and checkpoint_path.exists():
        print(f"  评估 Malcolm-Strict...")
        from malcolm_strict.rl.iqn_agent import IQNAgent, IQNConfig
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 从检查点中读取状态维度，确保匹配
        temp_checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if 'policy_net' in temp_checkpoint:
            # 从网络权重推断状态维度
            first_layer_weight = temp_checkpoint['policy_net']['state_encoder.0.weight']
            saved_state_dim = first_layer_weight.shape[1]
            print(f"  检测到模型状态维度: {saved_state_dim}")
        else:
            saved_state_dim = 19 + config.environment.num_nodes * 13
        del temp_checkpoint
        
        state_dim = saved_state_dim  # 使用检查点中的维度
        action_dim = config.environment.num_nodes
        
        # 使用配置文件中的 hidden_dim，确保与训练时一致
        iqn_config = IQNConfig(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=config.iqn.hidden_dim,  # 从配置获取，而非硬编码
            num_quantiles=config.iqn.num_quantiles,
            device=str(device)
        )
        agent = IQNAgent(config=iqn_config)
        agent.load(str(checkpoint_path))
        
        all_latencies = []
        all_violations = 0
        
        for ep_idx in range(args.episodes):
            latencies, violations = run_rl_episode(env, agent, device, seed=seeds[ep_idx])
            all_latencies.extend(latencies)
            all_violations += violations
        
        total = len(all_latencies)
        if total > 0:
            results['Malcolm-Strict'] = {
                'avg': np.mean(all_latencies),
                'p50': np.percentile(all_latencies, 50),
                'p99': np.percentile(all_latencies, 99),
                'p999': np.percentile(all_latencies, 99.9),
                'violation_rate': all_violations / total,
                'total_tasks': total
            }
    else:
        if checkpoint_path:
            print(f"  警告: 未找到模型检查点 {checkpoint_path}")
        else:
            print(f"  警告: 未找到任何 Malcolm-Strict 模型检查点")
            print(f"  请先训练模型: python main.py train --preset {args.preset}")
    
    # 打印结果 - 重点关注尾延迟
    print("\n" + "=" * 90)
    print("对比结果 (按 P99 延迟排序)")
    print("=" * 90)
    print(f"\n{'算法':<20} {'Avg Lat':<12} {'P50 Lat':<12} {'P99 Lat':<12} {'P99.9 Lat':<14} {'Violation':<10}")
    print("-" * 90)
    
    # 按 P99 延迟排序（尾延迟是核心指标）
    for name, r in sorted(results.items(), key=lambda x: x[1]['p99']):
        print(f"{name:<20} {r['avg']:>8.1f}μs   {r['p50']:>8.1f}μs   {r['p99']:>8.1f}μs   "
              f"{r['p999']:>10.1f}μs   {r['violation_rate']:>8.2%}")
    
    print()


if __name__ == '__main__':
    main()
