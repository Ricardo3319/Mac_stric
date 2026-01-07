"""
分析模型决策过程 - 检查状态表示和Q值分布
"""

import torch
import numpy as np
from malcolm_strict.utils.config import get_preset_config
from malcolm_strict.simulation.environment import MalcolmStrictEnv, SimulationConfig
from malcolm_strict.simulation.task_generator import WorkloadConfig
from malcolm_strict.rl.iqn_agent import IQNAgent, IQNConfig

def analyze_decision():
    # 加载配置
    config = get_preset_config('quick')
    
    # 创建环境
    workload_config = WorkloadConfig(
        arrival_rate=config.workload.arrival_rate,
        pareto_alpha=config.workload.service_time_alpha,
        deadline_factor=config.workload.deadline_factor
    )
    
    sim_config = SimulationConfig(
        num_nodes=config.environment.num_nodes,
        heterogeneous=False,  # 同质节点
        workload_config=workload_config,
        duration=10000.0
    )
    
    env = MalcolmStrictEnv(sim_config)
    
    # 状态维度
    state_dim = 19 + config.environment.num_nodes * 14  # STH(19) + node(6) + heartbeat(7) + speed(1)
    
    # 加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    iqn_config = IQNConfig(
        state_dim=state_dim,
        action_dim=config.environment.num_nodes,
        hidden_dim=config.iqn.hidden_dim,
        num_quantiles=config.iqn.num_quantiles,
        device=str(device)
    )
    agent = IQNAgent(config=iqn_config)
    
    checkpoint = torch.load("checkpoints/best_model/quick_best.pt", map_location=device)
    agent.policy_net.load_state_dict(checkpoint['policy_net'])
    agent.policy_net.eval()
    
    print("=" * 60)
    print("模型决策分析")
    print("=" * 60)
    
    # 重置环境并运行几步，让环境产生真实状态
    state = env.reset()
    
    # 先跑一些步让环境有真实数据
    for _ in range(50):
        action = np.random.randint(0, config.environment.num_nodes)
        state, reward, done, info = env.step(action)
        if done:
            state = env.reset()
    
    print("\n=== 状态向量分析 ===")
    print(f"状态维度: {len(state)}")
    print(f"期望维度: {state_dim}")
    
    # 分解状态
    sth_features = state[:19]
    realtime_features = state[19:19 + 16*3]
    heartbeat_features = state[19 + 16*3:]
    
    print(f"\n[1] STH特征 (19维):")
    print(f"  - 直方图桶: {sth_features[:16]}")
    print(f"  - 统计量: {sth_features[16:]}")
    
    print(f"\n[2] 实时节点特征 ({16*3}维):")
    realtime_reshaped = realtime_features.reshape(16, 3)
    for i in range(16):
        queue, load, has_task = realtime_reshaped[i]
        if queue > 0.01 or load > 0.01 or has_task > 0:
            print(f"  节点{i:2d}: 队列={queue:.3f}, 负载={load:.3f}, 有任务={has_task:.0f}")
    
    print(f"\n[3] 心跳特征 ({16*7}维):")
    heartbeat_reshaped = heartbeat_features.reshape(16, 7)
    print("  (仅显示非零节点)")
    for i in range(16):
        if np.any(heartbeat_reshaped[i] > 0.01):
            print(f"  节点{i:2d}: {heartbeat_reshaped[i]}")
    
    # 分析Q值
    print("\n=== Q值分析 ===")
    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
    
    with torch.no_grad():
        # 获取所有分位数值
        taus = torch.linspace(0, 1, 32).unsqueeze(0).to(device)
        quantile_values = agent.policy_net(state_tensor, taus)  # [1, 32, 16]
        
        # 计算不同风险度量
        mean_q = quantile_values.mean(dim=1).squeeze()  # 期望Q值
        cvar_10 = quantile_values[:, :3, :].mean(dim=1).squeeze()  # CVaR_0.1
        min_q = quantile_values.min(dim=1)[0].squeeze()  # 最小分位数
        
    print("\n按期望Q值排序 (从高到低):")
    sorted_idx = mean_q.argsort(descending=True)
    for rank, idx in enumerate(sorted_idx[:8]):
        print(f"  #{rank+1}: 节点{idx.item():2d}, 期望Q={mean_q[idx].item():.4f}, "
              f"CVaR={cvar_10[idx].item():.4f}, minQ={min_q[idx].item():.4f}")
    
    print("\n=== Q值分布可视化 ===")
    print("节点  " + "".join([f"{i:5d}" for i in range(16)]))
    print("期望Q:" + "".join([f"{mean_q[i].item():5.2f}" for i in range(16)]))
    print("CVaR :" + "".join([f"{cvar_10[i].item():5.2f}" for i in range(16)]))
    
    # 检查Q值差异
    q_max, q_min = mean_q.max().item(), mean_q.min().item()
    print(f"\nQ值范围: [{q_min:.4f}, {q_max:.4f}], 差异: {q_max - q_min:.4f}")
    
    if q_max - q_min < 0.01:
        print("\n⚠️  Q值几乎相同，模型未能区分不同节点！")
        print("    这通常是因为状态表示中节点特征不够区分度")
    
    # 多次采样检查一致性
    print("\n=== 动作选择一致性检查 (100次采样) ===")
    actions = []
    for _ in range(100):
        # 运行一步获取新状态
        state, _, done, _ = env.step(np.random.randint(0, 16))
        if done:
            state = env.reset()
        
        action = agent.select_action(state, epsilon=0.0, risk_averse=False)
        actions.append(action)
    
    unique, counts = np.unique(actions, return_counts=True)
    print(f"选择分布: {dict(zip(unique, counts))}")
    
    # 分析是否总是选择同一个节点
    if len(unique) <= 3:
        print("\n⚠️  模型几乎总是选择相同的1-3个节点！")
        print("    在同质节点环境下，这是次优行为")
    
if __name__ == "__main__":
    analyze_decision()
