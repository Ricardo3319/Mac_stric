# Malcolm-Strict: 微秒级尾延迟优化系统

基于分布式强化学习的微秒级尾延迟保障系统，实现P99.9延迟保障。

## 项目结构

```
malcolm_strict/
├── core/                   # 核心数据结构
│   ├── task.py            # 任务定义
│   ├── slack_histogram.py # Slack Time Histogram
│   ├── heartbeat.py       # 心跳消息
│   └── edf_scheduler.py   # EDF调度器
├── rl/                     # 强化学习模块
│   ├── reward.py          # 障碍奖励函数
│   ├── replay_buffer.py   # 经验回放
│   └── iqn_agent.py       # IQN智能体
├── simulation/             # 仿真环境
│   ├── task_generator.py  # 工作负载生成
│   ├── node.py            # 节点模型
│   └── environment.py     # SimPy环境
├── baselines/              # 基线算法
│   ├── jsq.py             # Join Shortest Queue
│   ├── power_of_d.py      # Power-of-d Choices
│   ├── malcolm_original.py # 原始Malcolm
│   └── random_balancer.py # 随机基线
├── experiments/            # 实验脚本
│   ├── evaluation.py      # 评估模块
│   ├── visualization.py   # 可视化
│   └── run_experiment.py  # 实验运行器
└── utils/                  # 工具模块
    ├── config.py          # 配置管理
    └── logging_utils.py   # 日志工具
```

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

### 训练模型

```bash
# 使用默认配置训练
python main.py train

# 使用预定义配置
python main.py train --preset small

# 使用自定义配置
python main.py train --config config.yaml
```

### 评估模型

```bash
# 评估时需使用与训练相同的 preset 配置
python main.py evaluate --preset small --checkpoint checkpoints/best_model.pt --episodes 100

# 或使用自定义配置文件
python main.py evaluate --config config.yaml --checkpoint checkpoints/best_model.pt --episodes 100
```

### 对比基线算法

```bash
python main.py compare --preset small --baselines jsq,power_of_2,malcolm --episodes 100
```

## 核心技术

### 1. Slack Time Histogram (STH)
- 16桶混合对数-线性分箱
- 0-20μs: 线性分箱 (2μs分辨率)
- 20μs+: 对数分箱
- 用于建模任务松弛时间分布

### 2. IQN (Implicit Quantile Networks)
- 分布式强化学习
- CVaR策略用于尾风险优化
- Huber分位数回归损失

### 3. 障碍奖励函数
```
成功: R = log(1 + ηs)
违约: R = -β · exp(γ|s|)
```

### 4. EDF调度器
- 非抢占式最早截止时间优先
- 惰性剪枝优化
- 准入控制

## 配置说明

主要配置参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_nodes` | 64 | 机架内服务器数量 |
| `num_cores_per_node` | 16 | 每服务器核心数 |
| `heartbeat_interval_us` | 50 | 心跳间隔 (微秒) |
| `num_quantiles` | 32 | IQN分位数数量 |
| `cvar_alpha` | 0.1 | CVaR风险水平 |
| `beta` | 10.0 | 违约惩罚强度 |

## 实验结果

系统目标：
- P99.9 延迟 < 1ms
- 违约率 < 1‰
- 吞吐量降低 < 5%

## 参考文献

- Malcolm: Multi-agent Learning for Cooperative Load Management
- Distributional Reinforcement Learning (IQN)
- Tail Latency Optimization in Datacenters

## 许可证

MIT License
