"""
日志工具模块
提供统一的日志配置和格式化
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
import json


class JsonFormatter(logging.Formatter):
    """JSON格式的日志格式化器"""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        # 添加额外数据
        if hasattr(record, 'extra_data'):
            log_data['extra'] = record.extra_data
        
        # 添加异常信息
        if record.exc_info:
            log_data['exception'] = self.formatException(record.exc_info)
        
        return json.dumps(log_data, ensure_ascii=False)


class ColoredFormatter(logging.Formatter):
    """带颜色的控制台日志格式化器"""
    
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
    }
    RESET = '\033[0m'
    
    def __init__(self, fmt: Optional[str] = None, use_colors: bool = True):
        super().__init__(fmt)
        self.use_colors = use_colors
    
    def format(self, record: logging.LogRecord) -> str:
        if self.use_colors and record.levelname in self.COLORS:
            color = self.COLORS[record.levelname]
            record.levelname = f"{color}{record.levelname}{self.RESET}"
        return super().format(record)


class MetricsLogger:
    """指标日志记录器，用于记录训练指标"""
    
    def __init__(self, log_dir: str, name: str = "metrics"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.metrics_file = self.log_dir / f"{name}.jsonl"
        self._step = 0
    
    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """记录指标"""
        if step is None:
            step = self._step
            self._step += 1
        
        record = {
            'step': step,
            'timestamp': datetime.utcnow().isoformat(),
            **metrics
        }
        
        with open(self.metrics_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    
    def load_metrics(self) -> list:
        """加载所有指标"""
        metrics = []
        if self.metrics_file.exists():
            with open(self.metrics_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        metrics.append(json.loads(line))
        return metrics


# 全局日志器缓存
_loggers: Dict[str, logging.Logger] = {}


def setup_logger(
    name: str = "malcolm_strict",
    level: int = logging.INFO,
    log_dir: Optional[str] = None,
    console: bool = True,
    file: bool = True,
    json_format: bool = False,
    use_colors: bool = True
) -> logging.Logger:
    """
    设置并返回日志器
    
    Args:
        name: 日志器名称
        level: 日志级别
        log_dir: 日志文件目录
        console: 是否输出到控制台
        file: 是否输出到文件
        json_format: 是否使用JSON格式
        use_colors: 是否使用颜色（仅控制台）
    
    Returns:
        配置好的日志器
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 清除现有处理器
    logger.handlers.clear()
    
    # 日志格式
    log_format = '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s'
    date_format = '%Y-%m-%d %H:%M:%S'
    
    # 控制台处理器
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        
        if json_format:
            console_handler.setFormatter(JsonFormatter())
        else:
            console_handler.setFormatter(
                ColoredFormatter(log_format, use_colors=use_colors)
            )
        
        logger.addHandler(console_handler)
    
    # 文件处理器
    if file and log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = log_path / f"{name}_{timestamp}.log"
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        
        if json_format:
            file_handler.setFormatter(JsonFormatter())
        else:
            file_handler.setFormatter(
                logging.Formatter(log_format, datefmt=date_format)
            )
        
        logger.addHandler(file_handler)
    
    # 缓存日志器
    _loggers[name] = logger
    
    return logger


def get_logger(name: str = "malcolm_strict") -> logging.Logger:
    """获取日志器（如果不存在则创建）"""
    if name not in _loggers:
        return setup_logger(name)
    return _loggers[name]


class TrainingLogger:
    """训练日志记录器，提供便捷的训练日志接口"""
    
    def __init__(
        self,
        log_dir: str,
        experiment_name: str = "experiment",
        console: bool = True
    ):
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        
        # 设置主日志器
        self.logger = setup_logger(
            name=f"training_{experiment_name}",
            log_dir=str(self.log_dir),
            console=console
        )
        
        # 设置指标日志器
        self.metrics = MetricsLogger(str(self.log_dir), f"{experiment_name}_metrics")
        
        # 记录训练开始时间
        self.start_time = datetime.now()
    
    def info(self, message: str) -> None:
        """记录信息日志"""
        self.logger.info(message)
    
    def debug(self, message: str) -> None:
        """记录调试日志"""
        self.logger.debug(message)
    
    def warning(self, message: str) -> None:
        """记录警告日志"""
        self.logger.warning(message)
    
    def error(self, message: str) -> None:
        """记录错误日志"""
        self.logger.error(message)
    
    def log_episode(
        self,
        episode: int,
        total_reward: float,
        avg_latency: float,
        p99_latency: float,
        violation_rate: float,
        **extra
    ) -> None:
        """记录回合信息"""
        self.metrics.log({
            'episode': episode,
            'total_reward': total_reward,
            'avg_latency': avg_latency,
            'p99_latency': p99_latency,
            'violation_rate': violation_rate,
            **extra
        }, step=episode)
        
        self.logger.info(
            f"Episode {episode:4d} | "
            f"Reward: {total_reward:8.2f} | "
            f"Avg Lat: {avg_latency:7.2f}μs | "
            f"P99: {p99_latency:8.2f}μs | "
            f"Violation: {violation_rate:.4%}"
        )
    
    def log_training_step(
        self,
        step: int,
        loss: float,
        q_value: float,
        **extra
    ) -> None:
        """记录训练步骤"""
        if step % 1000 == 0:
            self.metrics.log({
                'step': step,
                'loss': loss,
                'q_value': q_value,
                **extra
            }, step=step)
            
            self.logger.debug(
                f"Step {step:6d} | Loss: {loss:.6f} | Q-value: {q_value:.4f}"
            )
    
    def log_evaluation(
        self,
        episode: int,
        metrics: Dict[str, float]
    ) -> None:
        """记录评估结果"""
        self.logger.info(f"=== Evaluation at Episode {episode} ===")
        for key, value in metrics.items():
            self.logger.info(f"  {key}: {value:.4f}")
        
        self.metrics.log({
            'evaluation': True,
            **metrics
        }, step=episode)
    
    def log_checkpoint(self, episode: int, path: str) -> None:
        """记录检查点保存"""
        self.logger.info(f"Checkpoint saved at episode {episode}: {path}")
    
    def finish(self) -> None:
        """完成训练日志"""
        duration = datetime.now() - self.start_time
        self.logger.info(f"Training finished. Total time: {duration}")
