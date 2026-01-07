# Malcolm-Strict 项目状态报告

## 已完成的修复

### 1. 任务生成逻辑修复
- **问题**: 每步只生成1个任务，导致任务量不足
- **修复**: 按泊松分布生成，期望任务数 = arrival_rate / 1e6 * step_size

### 2. deadline_factor 硬编码问题
- **问题**: 环境中硬编码 `5.0 * service_time`
- **修复**: 使用 `task_generator.config.deadline_factor`

### 3. 公平对比脚本
- **问题**: 每次运行结果波动大
- **修复**: 使用固定随机种子序列，按 P99 排序

### 4. extreme 配置优化
- Pareto α: 1.2 → 1.1 (更重的尾部)
- deadline_factor: 2.0 → 1.5 (更严格)
- beta: 30 → 50 (更强惩罚)

## 当前对比结果 (small preset)

```
算法                 P99 Lat      P99.9 Lat    Violation
Malcolm-Strict       565.8μs      3736.9μs     40.38%
JSQ (5μs Delay)      556.2μs      3679.4μs     41.96%
Power-of-2           555.6μs      3675.8μs     42.22%
```

**结论**: 差距不明显，需要更极端的场景

## 下一步：使用 extreme 配置训练

```bash
# 删除旧模型
rm -rf checkpoints/*

# 使用极端配置训练 (约4-5小时)
python main.py train --preset extreme

# 对比测试
python run_fair_comparison.py --preset extreme --episodes 20
```

## 关键配置对比

| 参数 | small | extreme |
|------|-------|---------|
| Pareto α | 1.2 | 1.1 (更重尾) |
| deadline_factor | 2.0 | 1.5 (更严格) |
| arrival_rate | 30000 | 50000 (更高负载) |
| 训练回合 | 1000 | 5000 |

## 理论预期

根据技术文档 2.2 节：
- 当 α ≤ 1.1 时，Pareto 分布接近无限方差
- 传统的方差最小化策略在此场景下失效
- Malcolm-Strict 的 CVaR 优化应该显著优于启发式算法

## 文件结构

```
malcolm_strict/
├── simulation/
│   ├── environment.py  # 已修复任务生成和deadline
│   ├── task_generator.py
│   └── node.py
├── rl/
│   ├── iqn_agent.py    # IQN 分布RL
│   └── reward.py       # 障碍奖励函数
├── baselines/
│   ├── jsq.py          # 带真实延迟
│   └── power_of_d.py   # 带探测开销
└── utils/
    └── config.py       # 已更新 extreme 配置
```
