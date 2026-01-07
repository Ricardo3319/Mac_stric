"""
Heartbeat Payload: 心跳包数据结构

用于RDMA低延迟状态同步的紧凑心跳包格式。
总大小: 16字节 (适合单个PCIe事务)

设计特点:
- 极度紧凑: 16字节
- 包含STH的分位数摘要 (P10, P50)
- 支持过载告警标志
"""

import struct
from dataclasses import dataclass
from typing import Optional
import numpy as np


# 心跳标志位定义
FLAG_PANIC = 0x01      # 存在已违约任务
FLAG_IDLE = 0x02       # 节点空闲
FLAG_OVERLOAD = 0x04   # 节点过载
FLAG_HEALTHY = 0x00    # 正常状态


@dataclass
class HeartbeatPayload:
    """
    紧凑心跳消息结构 (16字节)
    
    字段布局:
    - Byte 0: node_id (uint8) - 节点ID (支持256节点/机架)
    - Byte 1: flags (uint8) - 状态标志
    - Byte 2-3: load_factor (uint16) - 归一化负载 (ρ × 1000)
    - Byte 4-5: slack_p10 (int16) - 10分位松弛时间 (最紧急任务群)
    - Byte 6-7: slack_p50 (int16) - 中位数松弛时间
    - Byte 8-11: queue_len (uint32) - 待处理任务数
    - Byte 12-15: reserved (uint32) - 预留字段
    
    Attributes:
        node_id: 节点唯一标识
        flags: 状态标志位
        load_factor: 归一化负载 (0-1000, 代表0%-100%)
        slack_p10: 10分位松弛时间 (微秒)
        slack_p50: 中位数松弛时间 (微秒)
        queue_len: 队列长度
        reserved: 预留字段
    """
    
    node_id: int = 0
    flags: int = FLAG_HEALTHY
    load_factor: int = 0  # ρ × 1000
    slack_p10: int = 0    # 微秒
    slack_p50: int = 0    # 微秒
    queue_len: int = 0
    reserved: int = 0
    
    # 结构体格式: 小端序
    # B=uint8, H=uint16, h=int16, I=uint32
    STRUCT_FORMAT = '<BBHhhII'
    SIZE = 16  # 字节
    
    def pack(self) -> bytes:
        """
        序列化为字节流 (用于网络传输)
        
        Returns:
            16字节的字节流
        """
        return struct.pack(
            self.STRUCT_FORMAT,
            self.node_id & 0xFF,
            self.flags & 0xFF,
            self.load_factor & 0xFFFF,
            self._clamp_int16(self.slack_p10),
            self._clamp_int16(self.slack_p50),
            self.queue_len & 0xFFFFFFFF,
            self.reserved & 0xFFFFFFFF
        )
    
    @classmethod
    def unpack(cls, data: bytes) -> 'HeartbeatPayload':
        """
        从字节流反序列化
        
        Args:
            data: 16字节的字节流
            
        Returns:
            HeartbeatPayload实例
        """
        if len(data) != cls.SIZE:
            raise ValueError(f"Expected {cls.SIZE} bytes, got {len(data)}")
        
        values = struct.unpack(cls.STRUCT_FORMAT, data)
        return cls(
            node_id=values[0],
            flags=values[1],
            load_factor=values[2],
            slack_p10=values[3],
            slack_p50=values[4],
            queue_len=values[5],
            reserved=values[6]
        )
    
    @staticmethod
    def _clamp_int16(value: int) -> int:
        """将值限制在int16范围内"""
        return max(-32768, min(32767, int(value)))
    
    @property
    def is_panic(self) -> bool:
        """检查是否存在已违约任务"""
        return bool(self.flags & FLAG_PANIC)
    
    @property
    def is_idle(self) -> bool:
        """检查节点是否空闲"""
        return bool(self.flags & FLAG_IDLE)
    
    @property
    def is_overload(self) -> bool:
        """检查节点是否过载"""
        return bool(self.flags & FLAG_OVERLOAD)
    
    @property
    def load_ratio(self) -> float:
        """获取负载比例 (0.0-1.0)"""
        return self.load_factor / 1000.0
    
    def set_panic(self, panic: bool = True):
        """设置Panic标志"""
        if panic:
            self.flags |= FLAG_PANIC
        else:
            self.flags &= ~FLAG_PANIC
    
    def set_idle(self, idle: bool = True):
        """设置空闲标志"""
        if idle:
            self.flags |= FLAG_IDLE
        else:
            self.flags &= ~FLAG_IDLE
    
    def set_overload(self, overload: bool = True):
        """设置过载标志"""
        if overload:
            self.flags |= FLAG_OVERLOAD
        else:
            self.flags &= ~FLAG_OVERLOAD
    
    def to_feature_vector(self) -> np.ndarray:
        """
        转换为特征向量 (用于RL输入)
        
        Returns:
            包含关键指标的特征向量
        """
        return np.array([
            self.load_ratio,
            self.slack_p10 / 100.0,  # 归一化
            self.slack_p50 / 100.0,
            self.queue_len / 100.0,
            float(self.is_panic),
            float(self.is_idle),
            float(self.is_overload),
        ], dtype=np.float32)
    
    def __repr__(self) -> str:
        status = []
        if self.is_panic:
            status.append("PANIC")
        if self.is_idle:
            status.append("IDLE")
        if self.is_overload:
            status.append("OVERLOAD")
        status_str = "|".join(status) if status else "HEALTHY"
        
        return (f"HeartbeatPayload(node={self.node_id}, "
                f"load={self.load_ratio:.1%}, "
                f"slack_p10={self.slack_p10}μs, "
                f"queue={self.queue_len}, "
                f"status={status_str})")


class GlobalStateTable:
    """
    全局状态表 (GST)
    
    存储所有节点的心跳信息，供调度器读取全网状态快照。
    在RDMA环境中，这块内存区域会被远程节点直接写入。
    """
    
    def __init__(self, num_nodes: int):
        """
        初始化全局状态表
        
        Args:
            num_nodes: 节点数量
        """
        self.num_nodes = num_nodes
        self.payloads = [HeartbeatPayload(node_id=i) for i in range(num_nodes)]
        self.timestamps = np.zeros(num_nodes, dtype=np.float64)  # 上次更新时间
    
    def update(self, payload: HeartbeatPayload, timestamp: float):
        """
        更新节点状态
        
        Args:
            payload: 心跳包
            timestamp: 时间戳
        """
        if 0 <= payload.node_id < self.num_nodes:
            self.payloads[payload.node_id] = payload
            self.timestamps[payload.node_id] = timestamp
    
    def get(self, node_id: int) -> Optional[HeartbeatPayload]:
        """获取指定节点的心跳信息"""
        if 0 <= node_id < self.num_nodes:
            return self.payloads[node_id]
        return None
    
    def get_all(self) -> list:
        """获取所有节点的心跳信息"""
        return self.payloads.copy()
    
    def get_state_matrix(self) -> np.ndarray:
        """
        获取状态矩阵 (用于RL输入)
        
        Returns:
            形状为 (num_nodes, feature_dim) 的状态矩阵
        """
        features = [p.to_feature_vector() for p in self.payloads]
        return np.stack(features, axis=0)
    
    def get_staleness(self, current_time: float) -> np.ndarray:
        """
        获取各节点信息的陈旧度 (当前时间 - 上次更新时间)
        
        Args:
            current_time: 当前时间
            
        Returns:
            各节点的陈旧度数组 (微秒)
        """
        return current_time - self.timestamps
    
    def find_best_node(self, exclude_nodes: set = None) -> int:
        """
        找到最佳目标节点 (基于简单启发式)
        
        选择标准:
        1. 不处于PANIC状态
        2. 负载最低
        3. slack_p10最大
        
        Args:
            exclude_nodes: 排除的节点集合
            
        Returns:
            最佳节点ID
        """
        exclude_nodes = exclude_nodes or set()
        best_node = -1
        best_score = float('-inf')
        
        for i, payload in enumerate(self.payloads):
            if i in exclude_nodes:
                continue
            if payload.is_panic:
                continue
            
            # 评分: 高slack + 低负载 = 好
            score = payload.slack_p10 - payload.load_factor
            if score > best_score:
                best_score = score
                best_node = i
        
        return best_node if best_node >= 0 else 0
    
    def __repr__(self) -> str:
        return f"GlobalStateTable(num_nodes={self.num_nodes})"
