#!/usr/bin/env python
"""
异构场景对比测试

测试 Malcolm-Strict 在以下场景的优势:
1. 异构节点 - 50%快节点 + 50%慢节点
2. 状态陈旧 - 大心跳延迟
3. 负载突发 - 周期性突发负载
"""

import argparse
import numpy as np
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from malcolm_strict.utils.config import Config, EnvironmentConfig, WorkloadConfig, IQNConfig, TrainingConfig, RewardConfig
from malcolm_strict.simulation.environment import MalcolmStrictEnv, SimulationConfig
from malcolm_strict.simulation.task_generator import WorkloadConfig as SimWorkloadConfig
from malcolm_strict.simulation.task_generator import ServiceDistribution, ArrivalDistribution
from malcolm_strict.baselines.base import GlobalState
from malcolm_strict.baselines.jsq import JSQBalancer
from malcolm_strict.baselines.power_of_d import PowerOfDBalancer
from malcolm_strict.baselines.random_balancer import RandomBalancer
from malcolm_strict.core.task import Task


def create_heterogeneous_environment(
    num_nodes=16,
    fast_ratio=0.5,
    fast_speed=1.0,
    slow_speed=0.3,  # 慢节点只有 30% 速度
    heartbeat_interval=200.0,  # 较大的心跳间隔，增加状态陈旧性
    arrival_rate=150000.0,
    pareto_alpha=1.2,
    deadline_factor=2.0,
    enable_burst=False,
    seed=42
):
    """创建异构仿真环境"""
    sim_workload = SimWorkloadConfig(
        arrival_rate=arrival_rate,
        service_dist=ServiceDistribution.BOUNDED_PARETO,
        pareto_alpha=pareto_alpha,
        pareto_xm=5.0,
        pareto_xmax=1000.0,
        deadline_factor=deadline_factor,
        # 突发配置
        arrival_dist=ArrivalDistribution.BURSTY if enable_burst else ArrivalDistribution.POISSON,
        burst_interval=50000.0,  # 50ms 突发一次
        burst_size=50,
        burst_deadline=30.0
    )
    
    sim_config = SimulationConfig(
        num_nodes=num_nodes,
        heterogeneous=True,  # 启用异构
        fast_node_ratio=fast_ratio,
        fast_node_speed=fast_speed,
        slow_node_speed=slow_speed,
        heartbeat_interval=heartbeat_interval,  # 增加心跳延迟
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
    parser = argparse.ArgumentParser(description='异构场景对比测试')
    parser.add_argument('--episodes', type=int, default=10, help='评估回合数')
    parser.add_argument('--scenario', type=str, default='heterogeneous',
                        choices=['heterogeneous', 'stale', 'burst', 'all'],
                        help='测试场景')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Malcolm-Strict 模型检查点')
    args = parser.parse_args()
    
    print("=" * 80)
    print("Malcolm-Strict 异构场景对比测试")
    print("=" * 80)
    
    # 定义场景配置
    scenarios = {
        'heterogeneous': {
            'name': '异构节点 (50%快+50%慢)',
            'fast_ratio': 0.5,
            'slow_speed': 0.3,  # 慢节点 30% 速度
            'heartbeat_interval': 50.0,
            'enable_burst': False
        },
        'stale': {
            'name': '状态陈旧 (200μs 心跳延迟)',
            'fast_ratio': 1.0,  # 同质
            'slow_speed': 1.0,
            'heartbeat_interval': 200.0,  # 大延迟
            'enable_burst': False
        },
        'burst': {
            'name': '负载突发 (周期性突发)',
            'fast_ratio': 1.0,  # 同质
            'slow_speed': 1.0,
            'heartbeat_interval': 50.0,
            'enable_burst': True
        },
        'all': {
            'name': '综合场景 (异构+陈旧+突发)',
            'fast_ratio': 0.5,
            'slow_speed': 0.3,
            'heartbeat_interval': 200.0,
            'enable_burst': True
        }
    }
    
    if args.scenario == 'all':
        test_scenarios = ['heterogeneous', 'stale', 'burst', 'all']
    else:
        test_scenarios = [args.scenario]
    
    # 查找检查点
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
    else:
        # 优先使用异构训练的模型（因为我们要测试异构场景）
        heterogeneous_checkpoint = Path("checkpoints/best_model/heterogeneous_best.pt")
        final_checkpoint = Path("checkpoints/final_model.pt")
        quick_checkpoint = Path("checkpoints/best_model/quick_best.pt")
        general_checkpoint = Path("checkpoints/best_model.pt")
        
        if heterogeneous_checkpoint.exists():
            checkpoint_path = heterogeneous_checkpoint
            print(f"使用异构训练模型: {checkpoint_path}")
        elif final_checkpoint.exists():
            checkpoint_path = final_checkpoint
            print(f"使用最终模型: {checkpoint_path}")
        elif quick_checkpoint.exists():
            checkpoint_path = quick_checkpoint
        elif general_checkpoint.exists():
            checkpoint_path = general_checkpoint
        else:
            checkpoint_path = None
    
    # 遍历所有测试场景
    for scenario_key in test_scenarios:
        scenario = scenarios[scenario_key]
        print(f"\n{'='*80}")
        print(f"场景: {scenario['name']}")
        print(f"{'='*80}")
        print(f"  快节点比例: {scenario['fast_ratio']*100:.0f}%")
        print(f"  慢节点速度: {scenario['slow_speed']*100:.0f}%")
        print(f"  心跳延迟: {scenario['heartbeat_interval']}μs")
        print(f"  负载突发: {'启用' if scenario['enable_burst'] else '禁用'}")
        
        # 创建环境
        env = create_heterogeneous_environment(
            fast_ratio=scenario['fast_ratio'],
            slow_speed=scenario['slow_speed'],
            heartbeat_interval=scenario['heartbeat_interval'],
            enable_burst=scenario['enable_burst']
        )
        
        num_nodes = 16
        baselines = {
            'JSQ': JSQBalancer(num_nodes, enable_realistic_delays=False),
            'JSQ (带延迟)': JSQBalancer(num_nodes, probe_delay_us=5.0, 
                                        enable_realistic_delays=True),
            'Power-of-2': PowerOfDBalancer(num_nodes, d=2, enable_realistic_delays=False),
            'Random': RandomBalancer(num_nodes)
        }
        
        print(f"\n运行 {args.episodes} 个回合的评估...")
        
        # 生成固定的种子序列
        base_seed = 42
        seeds = [base_seed + i * 100 for i in range(args.episodes)]
        
        results = {}
        
        # 评估基线算法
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
                    'p90': np.percentile(all_latencies, 90),
                    'p95': np.percentile(all_latencies, 95),
                    'p99': np.percentile(all_latencies, 99),
                    'p999': np.percentile(all_latencies, 99.9),
                    'violation_rate': all_violations / total,
                    'total_tasks': total
                }
        
        # 评估 Malcolm-Strict
        if checkpoint_path and checkpoint_path.exists():
            print(f"  评估 Malcolm-Strict...")
            from malcolm_strict.rl.iqn_agent import IQNAgent, IQNConfig
            
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            # 从检查点读取状态维度和 hidden_dim
            temp_checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if 'policy_net' in temp_checkpoint:
                first_layer_weight = temp_checkpoint['policy_net']['state_encoder.0.weight']
                saved_hidden_dim = first_layer_weight.shape[0]  # hidden_dim
                saved_state_dim = first_layer_weight.shape[1]   # state_dim
                print(f"    检测到模型: state_dim={saved_state_dim}, hidden_dim={saved_hidden_dim}")
            else:
                saved_state_dim = 19 + num_nodes * 14
                saved_hidden_dim = 256
            del temp_checkpoint
            
            iqn_config = IQNConfig(
                state_dim=saved_state_dim,
                action_dim=num_nodes,
                hidden_dim=saved_hidden_dim,  # 使用检测到的 hidden_dim
                num_quantiles=32,  # 匹配 heterogeneous 配置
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
                    'p90': np.percentile(all_latencies, 90),
                    'p95': np.percentile(all_latencies, 95),
                    'p99': np.percentile(all_latencies, 99),
                    'p999': np.percentile(all_latencies, 99.9),
                    'violation_rate': all_violations / total,
                    'total_tasks': total
                }
        else:
            print(f"  ⚠️ 未找到 Malcolm-Strict 检查点")
        
        # 打印结果
        print(f"\n对比结果 (按违约率排序)")  # 改为按违约率排序，更符合目标
        print("=" * 90)
        print(f"{'算法':<20} {'P50':>8} {'P90':>8} {'P95':>8} {'P99':>8} {'P99.9':>10} {'Violation':>10}")
        print("-" * 90)
        
        # 按违约率排序（这是核心优化目标）
        sorted_results = sorted(results.items(), key=lambda x: x[1]['violation_rate'])
        best_p99 = min(r[1]['p99'] for r in sorted_results) if sorted_results else float('inf')
        best_violation = sorted_results[0][1]['violation_rate'] if sorted_results else float('inf')
        
        for name, metrics in sorted_results:
            # 标记最佳
            p99_marker = "⭐" if metrics['p99'] == best_p99 else ""
            vio_marker = "✓" if metrics['violation_rate'] == best_violation else ""
            
            print(f"{name:<20} {metrics['p50']:>7.0f}μs {metrics['p90']:>7.0f}μs "
                  f"{metrics['p95']:>7.0f}μs {metrics['p99']:>7.0f}μs{p99_marker} {metrics['p999']:>9.0f}μs "
                  f"{metrics['violation_rate']*100:>9.2f}%{vio_marker}")
        
        print("=" * 90)
        
        # 性能对比分析
        if 'Malcolm-Strict' in results and 'JSQ' in results:
            ms = results['Malcolm-Strict']
            jsq = results['JSQ']
            
            p99_diff = (ms['p99'] - jsq['p99']) / jsq['p99'] * 100
            vio_diff = (ms['violation_rate'] - jsq['violation_rate']) / max(jsq['violation_rate'], 0.001) * 100
            
            print(f"\nMalcolm-Strict vs JSQ:")
            print(f"  P99 延迟: {'+' if p99_diff > 0 else ''}{p99_diff:.1f}%")
            print(f"  违约率:   {'+' if vio_diff > 0 else ''}{vio_diff:.1f}%")
            
            if p99_diff < 0 and vio_diff < 0:
                print(f"  ✅ Malcolm-Strict 在此场景下优于 JSQ!")
            elif p99_diff > 0 and vio_diff > 0:
                print(f"  ❌ Malcolm-Strict 在此场景下不如 JSQ")
            else:
                print(f"  ⚠️ 结果混合，需要权衡")


if __name__ == "__main__":
    main()
