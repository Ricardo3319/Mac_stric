"""
配置管理模块
支持从YAML/JSON加载和保存配置
"""

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List
from pathlib import Path


@dataclass
class EnvironmentConfig:
    """仿真环境配置"""
    num_nodes: int = 64  # 机架内服务器数量
    num_cores_per_node: int = 16  # 每服务器核心数
    heartbeat_interval_us: float = 50.0  # 心跳间隔 (微秒)
    network_delay_us: float = 2.0  # 网络延迟 (微秒)
    preemption_threshold_us: float = 5.0  # 抢占阈值 (微秒)
    max_simulation_time_us: float = 1_000_000.0  # 最大仿真时间 (微秒)
    # 异构节点配置
    heterogeneous: bool = False  # 是否启用异构节点
    fast_node_ratio: float = 0.5  # 快节点比例
    fast_node_speed: float = 1.0  # 快节点速度
    slow_node_speed: float = 0.3  # 慢节点速度


@dataclass
class WorkloadConfig:
    """工作负载配置"""
    arrival_rate: float = 10000.0  # 请求到达率 (req/s)
    service_time_distribution: str = "bounded_pareto"  # 服务时间分布
    service_time_min_us: float = 1.0  # 最小服务时间 (微秒)
    service_time_max_us: float = 10000.0  # 最大服务时间 (微秒)
    service_time_alpha: float = 1.2  # Pareto alpha 参数（更重的尾部）
    deadline_factor: float = 2.0  # 截止时间 = 服务时间 * factor（更严格）
    target_load: float = 0.85  # 目标负载（更高）


@dataclass
class HistogramConfig:
    """Slack Time Histogram 配置"""
    num_buckets: int = 16  # 桶数量
    delta_fine_us: float = 2.0  # 精细分辨率 (微秒)
    t_critical_us: float = 20.0  # 临界时间阈值 (微秒)
    decay_rate: float = 0.99  # 衰减率


@dataclass
class RewardConfig:
    """奖励函数配置"""
    beta: float = 50.0  # 违约惩罚强度 (增强)
    gamma: float = 0.3  # 违约惩罚衰减 (更陡峭)
    eta: float = 0.2  # 成功奖励缩放 (增强)
    alpha: float = 1.0  # 成功奖励形状
    reward_min: float = -1000.0  # 最小奖励（梯度裁剪）


@dataclass
class IQNConfig:
    """IQN 智能体配置"""
    # 网络架构
    state_dim: int = 32  # 状态维度
    action_dim: int = 64  # 动作维度（节点数）
    hidden_dim: int = 256  # 隐藏层维度
    embedding_dim: int = 64  # 嵌入维度
    num_quantiles: int = 32  # 分位数数量
    num_cosine_features: int = 64  # 余弦特征数
    
    # 训练参数
    learning_rate: float = 1e-4  # 降低学习率，更稳定收敛
    gamma: float = 0.99  # 折扣因子
    tau: float = 0.01  # 增加软更新系数，加快目标网络更新
    batch_size: int = 128  # 减小 batch size，增加更新频率
    buffer_size: int = 100_000
    
    # CVaR 配置
    cvar_alpha: float = 0.1  # CVaR 风险水平
    use_cvar: bool = True
    
    # 优先经验回放
    use_per: bool = True
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0
    per_beta_steps: int = 100_000


@dataclass
class TrainingConfig:
    """训练配置"""
    num_episodes: int = 1000
    max_steps_per_episode: int = 10000
    warmup_steps: int = 1000  # 减少 warmup 步数
    update_frequency: int = 4
    target_update_frequency: int = 500  # 更频繁更新目标网络
    save_frequency: int = 100
    eval_frequency: int = 50
    eval_episodes: int = 10
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"


@dataclass
class ExperimentConfig:
    """实验配置"""
    name: str = "default"
    seed: int = 42
    device: str = "cuda"  # cuda or cpu
    num_workers: int = 4
    
    # 评估指标
    target_latency_percentiles: List[float] = field(
        default_factory=lambda: [0.5, 0.9, 0.95, 0.99, 0.999]
    )
    deadline_violation_threshold: float = 0.001  # 1‰ 违约率阈值


@dataclass
class Config:
    """主配置类"""
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    histogram: HistogramConfig = field(default_factory=HistogramConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    iqn: IQNConfig = field(default_factory=IQNConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Config':
        """从字典创建"""
        return cls(
            environment=EnvironmentConfig(**data.get('environment', {})),
            workload=WorkloadConfig(**data.get('workload', {})),
            histogram=HistogramConfig(**data.get('histogram', {})),
            reward=RewardConfig(**data.get('reward', {})),
            iqn=IQNConfig(**data.get('iqn', {})),
            training=TrainingConfig(**data.get('training', {})),
            experiment=ExperimentConfig(**data.get('experiment', {}))
        )


def load_config(path: str) -> Config:
    """从文件加载配置"""
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    with open(path, 'r', encoding='utf-8') as f:
        if path.suffix in ['.yaml', '.yml']:
            try:
                import yaml
                data = yaml.safe_load(f)
            except ImportError:
                raise ImportError("PyYAML is required to load YAML config files")
        elif path.suffix == '.json':
            data = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {path.suffix}")
    
    return Config.from_dict(data)


def save_config(config: Config, path: str) -> None:
    """保存配置到文件"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    data = config.to_dict()
    
    with open(path, 'w', encoding='utf-8') as f:
        if path.suffix in ['.yaml', '.yml']:
            try:
                import yaml
                yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
            except ImportError:
                raise ImportError("PyYAML is required to save YAML config files")
        elif path.suffix == '.json':
            json.dump(data, f, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"Unsupported config file format: {path.suffix}")


def get_default_config() -> Config:
    """获取默认配置"""
    return Config()


# 预定义配置模板
PRESET_CONFIGS = {
    'small': Config(
        environment=EnvironmentConfig(num_nodes=16, num_cores_per_node=8),
        workload=WorkloadConfig(
            arrival_rate=250000.0,       # 高负载 (~78%)
            service_time_alpha=1.15,     # 重尾分布（更重）
            deadline_factor=2.0          # 适中截止时间
        ),
        reward=RewardConfig(
            beta=20.0,      # 适中惩罚
            gamma=0.3,      # 平缓增长
            eta=0.5         # 成功奖励
        ),
        iqn=IQNConfig(hidden_dim=128, num_quantiles=32, buffer_size=50000),
        training=TrainingConfig(
            num_episodes=1000, 
            max_steps_per_episode=500,
            warmup_steps=500,
            update_frequency=2,
            target_update_frequency=200,
            eval_frequency=50
        )
    ),
    'medium': Config(
        environment=EnvironmentConfig(num_nodes=64, num_cores_per_node=16),
        workload=WorkloadConfig(
            arrival_rate=50000.0,
            service_time_alpha=1.2,
            deadline_factor=2.0
        ),
        iqn=IQNConfig(hidden_dim=256, num_quantiles=32, buffer_size=100000),
        training=TrainingConfig(
            num_episodes=2000, 
            max_steps_per_episode=1000,
            warmup_steps=1000,
            update_frequency=4,
            target_update_frequency=500
        )
    ),
    'large': Config(
        environment=EnvironmentConfig(num_nodes=128, num_cores_per_node=32),
        workload=WorkloadConfig(
            arrival_rate=100000.0,
            service_time_alpha=1.2,
            deadline_factor=2.0
        ),
        iqn=IQNConfig(hidden_dim=512, num_quantiles=64, buffer_size=500000),
        training=TrainingConfig(
            num_episodes=5000, 
            max_steps_per_episode=2000,
            warmup_steps=2000
        )
    ),
    'debug': Config(
        environment=EnvironmentConfig(num_nodes=8, num_cores_per_node=4),
        workload=WorkloadConfig(
            arrival_rate=20000.0,
            service_time_alpha=1.2,
            deadline_factor=2.0
        ),
        iqn=IQNConfig(hidden_dim=64, num_quantiles=8, buffer_size=10000),
        training=TrainingConfig(
            num_episodes=50, 
            max_steps_per_episode=200, 
            eval_frequency=10, 
            warmup_steps=100,
            update_frequency=2,
            target_update_frequency=50
        )
    ),
    # 快速测试配置（约5分钟完成训练）
    'quick': Config(
        environment=EnvironmentConfig(num_nodes=16, num_cores_per_node=8),
        workload=WorkloadConfig(
            arrival_rate=200000.0,        # 中等负载 (~62%) - 降低以便学习
            service_time_alpha=1.2,       # 适中重尾分布
            deadline_factor=2.0           # 适中截止时间
        ),
        reward=RewardConfig(
            beta=10.0,      # 降低惩罚，让即时奖励更显著
            gamma=0.3,      # 平缓增长
            eta=2.0         # 高成功奖励
        ),
        iqn=IQNConfig(
            hidden_dim=128, 
            num_quantiles=16,
            buffer_size=30000,
            learning_rate=1e-3            # 提高学习率加速收敛
        ),
        training=TrainingConfig(
            num_episodes=300,             # 增加训练轮次
            max_steps_per_episode=500,    # 增加每轮步数
            warmup_steps=300,
            update_frequency=1,           # 每步都更新
            target_update_frequency=50,   # 更频繁同步目标网络
            eval_frequency=20,
            save_frequency=50
        )
    ),
    # 新增：极端场景配置（用于验证Malcolm-Strict优势）
    'extreme': Config(
        environment=EnvironmentConfig(num_nodes=16, num_cores_per_node=8),
        workload=WorkloadConfig(
            arrival_rate=280000.0,        # 超高负载（接近饱和 ~87%）
            service_time_alpha=1.05,      # 极重尾 Pareto(α=1.05) - 几乎无限方差
            deadline_factor=1.5,          # 严格的截止时间
            target_load=0.90              # 90%负载
        ),
        reward=RewardConfig(
            beta=20.0,      # 降低违约惩罚，避免梯度爆炸
            gamma=0.2,      # 更平缓的指数衰减
            eta=1.0         # 增加成功奖励权重
        ),
        iqn=IQNConfig(
            hidden_dim=256, 
            num_quantiles=64,             # 更多分位数，更精确估计
            buffer_size=200000,
            learning_rate=3e-4            # 稍大学习率，加快学习
        ),
        training=TrainingConfig(
            num_episodes=2000,            # 适中训练时间
            max_steps_per_episode=1000,
            warmup_steps=1000,            # 减少 warmup
            update_frequency=2,           # 更频繁更新
            target_update_frequency=200,  # 更频繁同步目标网络
            eval_frequency=50,
            save_frequency=100
        )
    ),
    # 异构节点配置（用于验证 Malcolm-Strict 优势）
    'heterogeneous': Config(
        environment=EnvironmentConfig(
            num_nodes=16, 
            num_cores_per_node=8,
            # 异构节点配置
            heterogeneous=True,
            fast_node_ratio=0.5,      # 50% 快节点
            fast_node_speed=1.0,      # 快节点正常速度
            slow_node_speed=0.3,      # 慢节点 30% 速度
            heartbeat_interval_us=100.0  # 稍大的心跳延迟
        ),
        workload=WorkloadConfig(
            arrival_rate=150000.0,    # 中等负载
            service_time_alpha=1.2,
            deadline_factor=2.0
        ),
        reward=RewardConfig(
            beta=15.0,
            gamma=0.3,
            eta=1.0
        ),
        iqn=IQNConfig(
            hidden_dim=256, 
            num_quantiles=32, 
            buffer_size=100000,
            learning_rate=5e-4
        ),
        training=TrainingConfig(
            num_episodes=500,
            max_steps_per_episode=500,
            warmup_steps=500,
            update_frequency=2,
            target_update_frequency=100,
            eval_frequency=25,
            save_frequency=50
        )
    )
}


def get_preset_config(name: str) -> Config:
    """获取预定义配置"""
    if name not in PRESET_CONFIGS:
        available = ', '.join(PRESET_CONFIGS.keys())
        raise ValueError(f"Unknown preset: {name}. Available: {available}")
    return PRESET_CONFIGS[name]
