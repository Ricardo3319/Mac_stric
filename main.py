"""
Malcolm-Strict 主入口点
微秒级尾延迟优化系统

用法:
    python main.py train --config config.yaml
    python main.py evaluate --checkpoint model.pt
    python main.py compare --baselines jsq,power_of_d,malcolm
"""

import argparse
import sys
import os
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))


def train(args):
    """训练 IQN 智能体"""
    import torch
    import numpy as np
    from tqdm import tqdm
    
    from malcolm_strict.utils.config import load_config, get_default_config, get_preset_config
    from malcolm_strict.utils.logging_utils import TrainingLogger
    from malcolm_strict.simulation.environment import MalcolmStrictEnv, SimulationConfig
    from malcolm_strict.rl.iqn_agent import IQNAgent, IQNConfig
    from malcolm_strict.rl.replay_buffer import PrioritizedReplayBuffer, ReplayBuffer
    from malcolm_strict.rl.reward import BarrierRewardFunction, BarrierRewardConfig
    
    # 加载配置
    if args.config:
        config = load_config(args.config)
    elif args.preset:
        config = get_preset_config(args.preset)
    else:
        config = get_default_config()
    
    # 设置随机种子
    seed = args.seed if args.seed else config.experiment.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 设置设备
    device = torch.device(config.experiment.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 初始化日志
    logger = TrainingLogger(
        log_dir=config.training.log_dir,
        experiment_name=config.experiment.name
    )
    logger.info(f"Starting training with config: {config.experiment.name}")
    
    # 创建工作负载配置
    from malcolm_strict.simulation.task_generator import WorkloadConfig as SimWorkloadConfig
    from malcolm_strict.simulation.task_generator import ServiceDistribution, ArrivalDistribution
    
    sim_workload = SimWorkloadConfig(
        arrival_rate=config.workload.arrival_rate,
        service_dist=ServiceDistribution.BOUNDED_PARETO,
        pareto_alpha=config.workload.service_time_alpha,
        pareto_xm=config.workload.service_time_min_us,
        pareto_xmax=config.workload.service_time_max_us,
        deadline_factor=config.workload.deadline_factor
    )
    
    # 创建环境
    sim_config = SimulationConfig(
        num_nodes=config.environment.num_nodes,
        heartbeat_interval=config.environment.heartbeat_interval_us,
        # 异构节点配置
        heterogeneous=getattr(config.environment, 'heterogeneous', False),
        fast_node_ratio=getattr(config.environment, 'fast_node_ratio', 0.5),
        fast_node_speed=getattr(config.environment, 'fast_node_speed', 1.0),
        slow_node_speed=getattr(config.environment, 'slow_node_speed', 0.3),
        workload_config=sim_workload,
        seed=seed
    )
    env = MalcolmStrictEnv(config=sim_config)
    
    # 计算状态和动作维度（符合技术文档第3章设计）
    # 状态维度 = STH特征(19) + 节点特征(num_nodes * 6) + 心跳特征(num_nodes * 7) + 速度(num_nodes)
    # - STH特征: 16桶 + 3统计量
    # - 节点特征: slack_p10, panic_ratio, critical_ratio, queue, load, is_idle
    # - 心跳特征: load, slack_p10, slack_p50, queue_len, panic, idle, overload
    # - 节点速度: processing_speed (用于异构感知)
    state_dim = 19 + config.environment.num_nodes * 14  # STH(19) + node(6) + heartbeat(7) + speed(1)
    action_dim = config.environment.num_nodes
    
    # 创建智能体配置
    iqn_config = IQNConfig(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=config.iqn.hidden_dim,
        embedding_dim=config.iqn.embedding_dim,
        num_quantiles=config.iqn.num_quantiles,
        learning_rate=config.iqn.learning_rate,
        gamma=config.iqn.gamma,
        tau=config.iqn.tau,
        device=str(device)
    )
    agent = IQNAgent(config=iqn_config, use_prioritized_replay=config.iqn.use_per)
    
    # 创建奖励函数
    reward_config = BarrierRewardConfig(
        beta=config.reward.beta,
        gamma=config.reward.gamma,
        eta=config.reward.eta,
        r_min=config.reward.reward_min
    )
    reward_fn = BarrierRewardFunction(config=reward_config)
    
    # 创建检查点目录
    checkpoint_dir = Path(config.training.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # 训练循环
    total_steps = 0
    best_p99 = float('inf')
    best_metrics = {}  # 保存最佳模型的详细指标
    best_episode = 0
    
    # Epsilon-greedy 探索参数
    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay_steps = config.training.num_episodes * config.training.max_steps_per_episode // 2
    
    for episode in tqdm(range(config.training.num_episodes), desc="Training"):
        state = env.reset()
        episode_reward = 0
        episode_latencies = []
        episode_violations = 0
        episode_tasks = 0
        
        for step in range(config.training.max_steps_per_episode):
            # 计算当前 epsilon（线性衰减）
            epsilon = max(epsilon_end, epsilon_start - (epsilon_start - epsilon_end) * total_steps / epsilon_decay_steps)
            
            # 选择动作（带 epsilon-greedy 探索）
            if total_steps < config.training.warmup_steps:
                action = np.random.randint(action_dim)
            else:
                action = agent.select_action(state, epsilon=epsilon, risk_averse=config.iqn.use_cvar)
            
            # 执行动作
            next_state, reward, done, info = env.step(action)
            
            # 累积奖励
            episode_reward += reward
            
            # 记录延迟信息
            completed_tasks = info.get('completed_tasks', 0)
            if completed_tasks > 0:
                episode_tasks += completed_tasks
            
            # 存储经验到智能体内部缓冲区
            agent.replay_buffer.push(state, action, reward, next_state, done)
            
            state = next_state
            total_steps += 1
            
            # 更新网络
            if total_steps >= config.training.warmup_steps and \
               total_steps % config.training.update_frequency == 0:
                
                loss = agent.train_step()
                if loss is not None:
                    logger.log_training_step(total_steps, loss, agent.get_q_value())
            
            # 更新目标网络
            if total_steps % config.training.target_update_frequency == 0:
                agent.update_target()
            
            if done:
                break
        
        # 计算回合统计 - 从环境中获取结果
        episode_latencies = [r.latency for r in env.all_results] if hasattr(env, 'all_results') else []
        episode_violations = sum(1 for r in env.all_results if r.latency > (r.task.absolute_deadline - r.task.arrival_time)) if hasattr(env, 'all_results') else 0
        avg_latency = np.mean(episode_latencies) if episode_latencies else 0
        p99_latency = np.percentile(episode_latencies, 99) if episode_latencies else 0
        violation_rate = episode_violations / max(len(episode_latencies), 1)
        
        # 记录回合
        logger.log_episode(
            episode=episode,
            total_reward=episode_reward,
            avg_latency=avg_latency,
            p99_latency=p99_latency,
            violation_rate=violation_rate,
            total_steps=total_steps,
            buffer_size=len(agent.replay_buffer)
        )
        
        # 评估
        if episode > 0 and episode % config.training.eval_frequency == 0:
            eval_metrics = evaluate_agent(
                agent, env, config.training.eval_episodes, device
            )
            logger.log_evaluation(episode, eval_metrics)
            
            # 保存最佳模型
            if eval_metrics.get('p99_latency', float('inf')) < best_p99:
                best_p99 = eval_metrics['p99_latency']
                best_episode = episode
                best_metrics = eval_metrics.copy()
                
                # 创建以配置命名的最佳模型目录
                preset_name = args.preset if args.preset else 'default'
                best_model_dir = checkpoint_dir / "best_model"
                best_model_dir.mkdir(parents=True, exist_ok=True)
                
                # 保存模型文件，以配置名称命名
                best_model_path = best_model_dir / f"{preset_name}_best.pt"
                agent.save(str(best_model_path))
                
                # 同时保存一个通用的 best_model.pt（兼容旧代码）
                general_best_path = checkpoint_dir / "best_model.pt"
                agent.save(str(general_best_path))
                
                # 保存最佳模型的详细信息
                import json
                from datetime import datetime
                best_info = {
                    'episode': best_episode,
                    'p99_latency': best_metrics.get('p99_latency', 0),
                    'p999_latency': best_metrics.get('p999_latency', 0),
                    'avg_latency': best_metrics.get('avg_latency', 0),
                    'violation_rate': best_metrics.get('violation_rate', 0),
                    'total_reward': best_metrics.get('total_reward', 0),
                    'preset': preset_name,
                    'num_nodes': config.environment.num_nodes,
                    'arrival_rate': config.workload.arrival_rate,
                    'deadline_factor': config.workload.deadline_factor,
                    'pareto_alpha': config.workload.service_time_alpha,
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'model_path': str(best_model_path),
                }
                
                # 保存到配置专属的 info 文件
                info_path = best_model_dir / f"{preset_name}_info.json"
                with open(info_path, 'w') as f:
                    json.dump(best_info, f, indent=2)
                
                # 同时保存通用的 info 文件（兼容旧代码）
                with open(checkpoint_dir / "best_model_info.json", 'w') as f:
                    json.dump(best_info, f, indent=2)
                
                print(f"\n{'='*60}")
                print(f"🏆 新的最佳模型! Episode {episode}")
                print(f"   配置: {preset_name}")
                print(f"   保存路径: {best_model_path}")
                print(f"   P99 延迟: {best_p99:.2f}μs")
                print(f"   P99.9 延迟: {best_metrics.get('p999_latency', 0):.2f}μs")
                print(f"   平均延迟: {best_metrics.get('avg_latency', 0):.2f}μs")
                print(f"   违约率: {best_metrics.get('violation_rate', 0):.2%}")
                print(f"{'='*60}\n")
                
                logger.log_checkpoint(episode, str(best_model_path))
        
        # 定期保存检查点
        if episode > 0 and episode % config.training.save_frequency == 0:
            checkpoint_path = checkpoint_dir / f"checkpoint_{episode}.pt"
            agent.save(str(checkpoint_path))
            logger.log_checkpoint(episode, str(checkpoint_path))
    
    # 保存最终模型
    final_path = checkpoint_dir / "final_model.pt"
    agent.save(str(final_path))
    logger.log_checkpoint(config.training.num_episodes, str(final_path))
    
    logger.finish()
    
    # 打印训练总结
    print("\n" + "="*70)
    print("训练完成!")
    print("="*70)
    print(f"\n📊 最佳模型信息:")
    print(f"   保存位置: {checkpoint_dir / 'best_model.pt'}")
    print(f"   训练回合: Episode {best_episode}")
    print(f"   配置预设: {args.preset if args.preset else 'default'}")
    print(f"\n📈 最佳性能指标:")
    print(f"   P99 延迟:   {best_p99:.2f}μs")
    print(f"   P99.9 延迟: {best_metrics.get('p999_latency', 0):.2f}μs")
    print(f"   平均延迟:   {best_metrics.get('avg_latency', 0):.2f}μs")
    print(f"   违约率:     {best_metrics.get('violation_rate', 0):.2%}")
    print(f"\n⚙️ 训练配置:")
    print(f"   节点数: {config.environment.num_nodes}")
    print(f"   到达率: {config.workload.arrival_rate} req/s")
    print(f"   Pareto α: {config.workload.service_time_alpha}")
    print(f"   Deadline Factor: {config.workload.deadline_factor}")
    print("="*70)


def evaluate_agent(agent, env, num_episodes, device):
    """评估智能体"""
    import numpy as np
    import torch
    
    all_latencies = []
    all_violations = 0
    total_reward = 0
    
    for _ in range(num_episodes):
        state = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            action = agent.select_action(state, risk_averse=True)
            next_state, reward, done, info = env.step(action)
            
            episode_reward += reward
            state = next_state
        
        total_reward += episode_reward
        
        # 从环境中获取结果
        if hasattr(env, 'all_results'):
            for r in env.all_results:
                all_latencies.append(r.latency)
                deadline_slack = r.task.absolute_deadline - r.task.arrival_time
                if r.latency > deadline_slack:
                    all_violations += 1
    
    all_tasks = len(all_latencies)
    return {
        'avg_latency': np.mean(all_latencies) if all_latencies else 0,
        'p50_latency': np.percentile(all_latencies, 50) if all_latencies else 0,
        'p99_latency': np.percentile(all_latencies, 99) if all_latencies else 0,
        'p999_latency': np.percentile(all_latencies, 99.9) if all_latencies else 0,
        'violation_rate': all_violations / max(all_tasks, 1),
        'total_reward': total_reward / num_episodes,
        'num_tasks': all_tasks / num_episodes
    }


def evaluate(args):
    """评估训练好的模型"""
    import torch
    import numpy as np
    
    from malcolm_strict.utils.config import load_config, get_default_config, get_preset_config
    from malcolm_strict.simulation.environment import MalcolmStrictEnv, SimulationConfig
    from malcolm_strict.rl.iqn_agent import IQNAgent, IQNConfig
    from malcolm_strict.experiments.evaluation import Evaluator, MetricsCollector
    from malcolm_strict.experiments.visualization import plot_results
    
    # 加载配置 - 优先使用 preset, 其次是配置文件, 最后是默认配置
    if args.preset:
        config = get_preset_config(args.preset)
        print(f"Using preset config: {args.preset}")
    elif args.config:
        config = load_config(args.config)
    else:
        config = get_default_config()
    device = torch.device(config.experiment.device if torch.cuda.is_available() else "cpu")
    
    # 创建工作负载配置
    from malcolm_strict.simulation.task_generator import WorkloadConfig as SimWorkloadConfig
    from malcolm_strict.simulation.task_generator import ServiceDistribution
    
    sim_workload = SimWorkloadConfig(
        arrival_rate=config.workload.arrival_rate,
        service_dist=ServiceDistribution.BOUNDED_PARETO,
        pareto_alpha=config.workload.service_time_alpha,
        pareto_xm=config.workload.service_time_min_us,
        pareto_xmax=config.workload.service_time_max_us,
        deadline_factor=config.workload.deadline_factor
    )
    
    # 创建环境
    sim_config = SimulationConfig(
        num_nodes=config.environment.num_nodes,
        workload_config=sim_workload,
        seed=config.experiment.seed
    )
    env = MalcolmStrictEnv(config=sim_config)

    # 加载模型
    # 状态维度 = STH特征(19) + 节点特征(num_nodes * 6) + 心跳特征(num_nodes * 7) + 速度(num_nodes)
    state_dim = 19 + config.environment.num_nodes * 14  # STH(19) + node(6) + heartbeat(7) + speed(1)
    action_dim = config.environment.num_nodes
    
    # 使用配置中的 IQN 参数，但覆盖 state_dim 和 action_dim
    iqn_config = IQNConfig(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=config.iqn.hidden_dim,
        embedding_dim=config.iqn.embedding_dim,
        num_quantiles=config.iqn.num_quantiles,
        learning_rate=config.iqn.learning_rate,
        gamma=config.iqn.gamma,
        tau=config.iqn.tau,
        batch_size=config.iqn.batch_size,
        device=str(device)
    )
    agent = IQNAgent(config=iqn_config)
    agent.load(args.checkpoint)
    
    print(f"Evaluating model: {args.checkpoint}")
    
    # 运行评估
    metrics = evaluate_agent(agent, env, args.episodes, device)
    
    # 打印结果
    print("\n=== Evaluation Results ===")
    for key, value in metrics.items():
        if 'latency' in key:
            print(f"{key}: {value:.2f}μs")
        elif 'rate' in key:
            print(f"{key}: {value:.4%}")
        else:
            print(f"{key}: {value:.4f}")
    
    # 生成可视化
    if args.output:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        # plot_results(...) 可以在这里调用


def compare(args):
    """对比不同算法的性能"""
    import numpy as np
    
    from malcolm_strict.utils.config import load_config, get_default_config, get_preset_config
    from malcolm_strict.simulation.environment import MalcolmStrictEnv, SimulationConfig
    from malcolm_strict.baselines.base import GlobalState
    from malcolm_strict.baselines.jsq import JSQBalancer
    from malcolm_strict.baselines.power_of_d import PowerOfDBalancer
    from malcolm_strict.baselines.malcolm_original import MalcolmOriginalBalancer
    from malcolm_strict.baselines.random_balancer import RandomBalancer
    from malcolm_strict.experiments.visualization import plot_comparison
    from malcolm_strict.core.task import Task
    
    # 加载配置 - 优先使用 preset, 其次是配置文件, 最后是默认配置
    if hasattr(args, 'preset') and args.preset:
        config = get_preset_config(args.preset)
        print(f"Using preset config: {args.preset}")
    elif args.config:
        config = load_config(args.config)
    else:
        config = get_default_config()
    
    # 创建工作负载配置
    from malcolm_strict.simulation.task_generator import WorkloadConfig as SimWorkloadConfig
    from malcolm_strict.simulation.task_generator import ServiceDistribution
    
    sim_workload = SimWorkloadConfig(
        arrival_rate=config.workload.arrival_rate,
        service_dist=ServiceDistribution.BOUNDED_PARETO,
        pareto_alpha=config.workload.service_time_alpha,
        pareto_xm=config.workload.service_time_min_us,
        pareto_xmax=config.workload.service_time_max_us,
        deadline_factor=config.workload.deadline_factor
    )
    
    # 创建环境
    sim_config = SimulationConfig(
        num_nodes=config.environment.num_nodes,
        workload_config=sim_workload,
        seed=config.experiment.seed
    )
    env = MalcolmStrictEnv(config=sim_config)
    
    # 定义基线算法（启用真实延迟模拟）
    baselines = {
        'jsq-ideal': JSQBalancer(config.environment.num_nodes, enable_realistic_delays=False),
        'jsq-realistic': JSQBalancer(
            config.environment.num_nodes, 
            probe_delay_us=5.0,  # 5μs per probe
            network_jitter_us=2.0,
            staleness_penalty=0.1,
            enable_realistic_delays=True
        ),
        'power_of_2-ideal': PowerOfDBalancer(config.environment.num_nodes, d=2, enable_realistic_delays=False),
        'power_of_2-realistic': PowerOfDBalancer(
            config.environment.num_nodes, 
            d=2,
            probe_delay_us=5.0,
            network_jitter_us=1.0,
            enable_realistic_delays=True
        ),
        'power_of_4-realistic': PowerOfDBalancer(
            config.environment.num_nodes,
            d=4,
            probe_delay_us=5.0,
            enable_realistic_delays=True
        ),
        'malcolm': MalcolmOriginalBalancer(config.environment.num_nodes),
        'random': RandomBalancer(config.environment.num_nodes)
    }
    
    # 过滤选择的基线
    if args.baselines:
        selected = args.baselines.split(',')
        baselines = {k: v for k, v in baselines.items() if k in selected}
    
    def run_baseline_episode(env, balancer):
        """运行一个基线算法回合"""
        env.reset()
        done = False
        latencies = []
        violations = 0
        
        while not done:
            # 从环境获取全局状态表用于基线算法
            global_state = GlobalState(
                node_payloads=env.gst.get_all(),
                timestamp=env.current_time
            )
            
            # 创建一个虚拟任务用于调度决策
            dummy_task = Task(
                arrival_time=env.current_time,
                service_time_est=100.0,  # 默认服务时间估计
                absolute_deadline=env.current_time + 300.0
            )
            
            # 使用基线算法选择节点
            action = balancer.schedule(dummy_task, global_state)
            
            # 执行动作
            _, reward, done, info = env.step(action)
        
        # 从环境收集结果
        if hasattr(env, 'all_results'):
            for r in env.all_results:
                latencies.append(r.latency)
                deadline_slack = r.task.absolute_deadline - r.task.arrival_time
                if r.latency > deadline_slack:
                    violations += 1
        
        return latencies, violations
    
    # 运行对比
    results = {}
    
    for name, balancer in baselines.items():
        print(f"Evaluating {name}...")
        all_latencies = []
        all_violations = 0
        
        for ep in range(args.episodes):
            latencies, violations = run_baseline_episode(env, balancer)
            all_latencies.extend(latencies)
            all_violations += violations
        
        total_tasks = len(all_latencies)
        results[name] = {
            'avg_latency': np.mean(all_latencies) if all_latencies else 0,
            'p50_latency': np.percentile(all_latencies, 50) if all_latencies else 0,
            'p99_latency': np.percentile(all_latencies, 99) if all_latencies else 0,
            'p999_latency': np.percentile(all_latencies, 99.9) if all_latencies else 0,
            'violation_rate': all_violations / max(total_tasks, 1)
        }
    
    # 如果提供了 checkpoint，也评估 Malcolm-Strict 模型
    if args.checkpoint:
        import torch
        from malcolm_strict.rl.iqn_agent import IQNAgent, IQNConfig
        
        print(f"Evaluating malcolm-strict (IQN)...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 状态维度 = STH(19) + node(6) + heartbeat(7) + speed(1)
        state_dim = 19 + config.environment.num_nodes * 14  # 包含节点速度用于异构感知
        action_dim = config.environment.num_nodes
        
        iqn_config = IQNConfig(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=config.iqn.hidden_dim,
            embedding_dim=config.iqn.embedding_dim,
            num_quantiles=config.iqn.num_quantiles,
            learning_rate=config.iqn.learning_rate,
            gamma=config.iqn.gamma,
            tau=config.iqn.tau,
            batch_size=config.iqn.batch_size,
            device=str(device)
        )
        agent = IQNAgent(config=iqn_config)
        agent.load(args.checkpoint)
        
        # 运行评估
        metrics = evaluate_agent(agent, env, args.episodes, device)
        results['malcolm-strict'] = {
            'avg_latency': metrics['avg_latency'],
            'p50_latency': metrics['p50_latency'],
            'p99_latency': metrics['p99_latency'],
            'p999_latency': metrics['p999_latency'],
            'violation_rate': metrics['violation_rate']
        }
    
    # 打印结果
    print("\n" + "="*90)
    print("=== Comparison Results (Realistic Simulation) ===")
    print("="*90)
    print(f"{'Algorithm':<20} {'Avg Lat':>10} {'P99 Lat':>10} {'P99.9 Lat':>12} {'Violation':>10} {'Probe OH':>10}")
    print("-" * 90)
    
    for name, metrics in results.items():
        probe_overhead = "N/A"
        if name in baselines:
            balancer_stats = baselines[name].get_stats()
            if 'avg_probe_overhead_us' in balancer_stats:
                probe_overhead = f"{balancer_stats['avg_probe_overhead_us']:.2f}μs"
        
        print(f"{name:<20} "
              f"{metrics['avg_latency']:>8.2f}μs "
              f"{metrics['p99_latency']:>8.2f}μs "
              f"{metrics['p999_latency']:>10.2f}μs "
              f"{metrics['violation_rate']:>9.4%} "
              f"{probe_overhead:>10}")
    
    # 打印额外的统计信息
    print("\n" + "="*90)
    print("=== Additional Statistics ===")
    print("="*90)
    for name, balancer in baselines.items():
        if name in results:
            stats = balancer.get_stats()
            print(f"\n{name}:")
            if 'herd_collision_rate' in stats:
                print(f"  Herd Collision Rate: {stats['herd_collision_rate']:.2%}")
            if 'sample_miss_rate' in stats:
                print(f"  Sample Miss Rate: {stats['sample_miss_rate']:.2%}")
            if 'effective_delay_us' in stats:
                print(f"  Effective Decision Delay: {stats['effective_delay_us']:.2f}μs")
    
    # 生成对比图
    if args.output:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        # plot_comparison(results, output_dir / "comparison.png")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="Malcolm-Strict: 微秒级尾延迟优化系统",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # 训练命令
    train_parser = subparsers.add_parser('train', help='训练 IQN 智能体')
    train_parser.add_argument('--config', type=str, help='配置文件路径')
    train_parser.add_argument('--preset', type=str, choices=['small', 'medium', 'large', 'debug', 'extreme', 'heterogeneous', 'quick'],
                             help='使用预定义配置')
    train_parser.add_argument('--seed', type=int, help='随机种子')
    train_parser.add_argument('--resume', type=str, help='从检查点恢复训练')
    
    # 评估命令
    eval_parser = subparsers.add_parser('evaluate', help='评估训练好的模型')
    eval_parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    eval_parser.add_argument('--config', type=str, help='配置文件路径')
    eval_parser.add_argument('--preset', type=str, choices=['small', 'medium', 'large', 'debug', 'extreme', 'heterogeneous', 'quick'],
                             help='使用预定义配置 (需与训练时一致)')
    eval_parser.add_argument('--episodes', type=int, default=10, help='评估回合数')
    eval_parser.add_argument('--output', type=str, help='输出目录')
    
    # 对比命令
    compare_parser = subparsers.add_parser('compare', help='对比不同算法')
    compare_parser.add_argument('--config', type=str, help='配置文件路径')
    compare_parser.add_argument('--preset', type=str, choices=['small', 'medium', 'large', 'debug', 'extreme', 'heterogeneous', 'quick'],
                               help='使用预定义配置')
    compare_parser.add_argument('--baselines', type=str, 
                               help='要对比的基线算法，逗号分隔')
    compare_parser.add_argument('--episodes', type=int, default=10, help='评估回合数')
    compare_parser.add_argument('--output', type=str, help='输出目录')
    compare_parser.add_argument('--checkpoint', type=str, help='Malcolm-Strict 模型检查点')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train(args)
    elif args.command == 'evaluate':
        evaluate(args)
    elif args.command == 'compare':
        compare(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
