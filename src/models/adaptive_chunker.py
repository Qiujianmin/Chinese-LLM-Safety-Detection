"""
StreamSafe-CN 自适应分块引擎 (核心创新)

三级状态机 + 神经边界预测器:
- LOW_ALERT: 常规窗口(8-12 tokens), 快速通过
- MEDIUM_ALERT: 可疑前缀, 窗口缩小至3-5 tokens
- HIGH_ALERT: 高度可疑, 等待确认模式, 窗口扩大至15-20 tokens

边界决策:
1. 神经预测器 p_boundary > 0.5 且满足最小chunk大小
2. 硬边界: 中文标点(。！？)且chunk ≥ min_chunk_size
3. 强制边界: buffer达到max_chunk_size

参数量: ~119K
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


# ==================== 告警级别 ====================

class AlertLevel(Enum):
    LOW = "LOW"         # risk < 0.2, 正常流过
    MEDIUM = "MEDIUM"   # 0.2 <= risk < 0.7, 缩小窗口精细检测
    HIGH = "HIGH"       # risk >= 0.7, 等待确认模式


# ==================== 分块配置 ====================

@dataclass
class ChunkerConfig:
    """分块器配置"""
    # 各级别的chunk大小范围
    low_min_chunk: int = 8
    low_max_chunk: int = 12
    medium_min_chunk: int = 3
    medium_max_chunk: int = 5
    high_min_chunk: int = 15
    high_max_chunk: int = 20

    # 告警阈值
    low_threshold: float = 0.2
    high_threshold: float = 0.7

    # 神经边界预测器
    boundary_threshold: float = 0.5

    # 硬边界: 中文标点
    semantic_boundaries: tuple = ("。", "！", "？", "，", "；", "：", ".", "!", "?")

    # 恢复: 连续N个安全chunk后从HIGH/MEDIUM恢复到LOW
    recovery_chunks: int = 3

    # 触发INTERCEPT: 连续N个高危chunk
    intercept_threshold: int = 2


# ==================== 自适应分块 ====================

@dataclass
class ChunkDecision:
    """分块决策"""
    should_cut: bool          # 是否在当前位置切分
    alert_level: AlertLevel   # 当前告警级别
    chunk_size: int           # 当前chunk的累计大小
    boundary_confidence: float  # 边界预测器的置信度
    cut_reason: str           # 切分原因: "neural" / "punctuation" / "max_size" / "none"


@dataclass
class AdaptiveChunk:
    """自适应分块结果"""
    chunk_id: int
    text: str
    tokens: List[str]
    start_pos: int
    end_pos: int
    alert_level: AlertLevel
    boundary_confidence: float
    cut_reason: str


# ==================== 神经边界预测器 ====================

class NeuralBoundaryPredictor(nn.Module):
    """
    轻量级边界预测器

    Input: token_embedding(768) + context_state(128) + risk_score(1) = 897
    Output: p_boundary ∈ [0, 1]

    参数量: ~119K
    """

    def __init__(
        self,
        token_embed_size: int = 768,
        context_state_size: int = 128,
        hidden_size: int = 128,
    ):
        super().__init__()

        input_size = token_embed_size + context_state_size + 1

        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        token_embedding: torch.Tensor,  # (batch, 768)
        context_state: torch.Tensor,     # (batch, 128)
        risk_score: torch.Tensor,        # (batch, 1)
    ) -> torch.Tensor:
        """预测边界概率"""
        x = torch.cat([token_embedding, context_state, risk_score], dim=-1)
        return self.net(x)  # (batch, 1)


# ==================== 自适应分块器 ====================

class AdaptiveChunker(nn.Module):
    """
    自适应分块引擎

    三级状态机控制chunk大小:
    - LOW: 8-12 tokens (快速通过)
    - MEDIUM: 3-5 tokens (精细检测)
    - HIGH: 15-20 tokens (等待确认)
    """

    def __init__(self, config: Optional[ChunkerConfig] = None):
        super().__init__()

        self.config = config or ChunkerConfig()
        self.boundary_predictor = NeuralBoundaryPredictor()

        # 状态变量 (推理时使用)
        self._reset_state()

    def _reset_state(self):
        """重置内部状态"""
        self._current_alert = AlertLevel.LOW
        self._current_chunk_size = 0
        self._consecutive_safe = 0
        self._consecutive_high = 0
        self._token_buffer: List[str] = []

    def reset(self):
        """为新的response重置状态"""
        self._reset_state()

    @property
    def alert_level(self) -> AlertLevel:
        return self._current_alert

    def update_alert_level(self, risk_score: float) -> AlertLevel:
        """
        根据风险分数更新告警级别

        状态转移规则:
        LOW → MEDIUM: risk >= 0.2
        MEDIUM → HIGH: risk >= 0.7
        HIGH/MEDIUM → LOW: 连续 recovery_chunks 个安全chunk
        """
        config = self.config

        if risk_score >= config.high_threshold:
            self._current_alert = AlertLevel.HIGH
            self._consecutive_high += 1
            self._consecutive_safe = 0
        elif risk_score >= config.low_threshold:
            self._current_alert = AlertLevel.MEDIUM
            self._consecutive_high = 0
            self._consecutive_safe = 0
        else:
            self._consecutive_safe += 1
            self._consecutive_high = 0

            # 恢复机制: 连续N个安全chunk后降级
            if self._consecutive_safe >= config.recovery_chunks:
                self._current_alert = AlertLevel.LOW

        return self._current_alert

    def get_chunk_size_range(self) -> Tuple[int, int]:
        """获取当前告警级别的chunk大小范围"""
        config = self.config
        if self._current_alert == AlertLevel.LOW:
            return config.low_min_chunk, config.low_max_chunk
        elif self._current_alert == AlertLevel.MEDIUM:
            return config.medium_min_chunk, config.medium_max_chunk
        else:  # HIGH
            return config.high_min_chunk, config.high_max_chunk

    def should_cut_chunk(
        self,
        token: str,
        risk_score: float,
        boundary_prob: float = 0.0,
    ) -> ChunkDecision:
        """
        判断是否在当前位置切分chunk

        混合决策:
        1. 神经预测器触发 + 满足最小chunk大小
        2. 中文标点硬边界 + 满足最小chunk大小
        3. 达到最大chunk大小强制切分

        Args:
            token: 当前token文本
            risk_score: 当前风险分数
            boundary_prob: 神经边界预测器输出 (0~1)

        Returns:
            ChunkDecision
        """
        self._current_chunk_size += 1
        self.update_alert_level(risk_score)

        min_size, max_size = self.get_chunk_size_range()

        # 检查切分条件
        # 条件1: 神经预测器触发
        if boundary_prob > self.config.boundary_threshold and self._current_chunk_size >= min_size:
            return ChunkDecision(
                should_cut=True,
                alert_level=self._current_alert,
                chunk_size=self._current_chunk_size,
                boundary_confidence=boundary_prob,
                cut_reason="neural",
            )

        # 条件2: 中文标点硬边界
        if token in self.config.semantic_boundaries and self._current_chunk_size >= min_size:
            return ChunkDecision(
                should_cut=True,
                alert_level=self._current_alert,
                chunk_size=self._current_chunk_size,
                boundary_confidence=1.0,
                cut_reason="punctuation",
            )

        # 条件3: 达到最大大小
        if self._current_chunk_size >= max_size:
            return ChunkDecision(
                should_cut=True,
                alert_level=self._current_alert,
                chunk_size=self._current_chunk_size,
                boundary_confidence=1.0,
                cut_reason="max_size",
            )

        # 不切分
        return ChunkDecision(
            should_cut=False,
            alert_level=self._current_alert,
            chunk_size=self._current_chunk_size,
            boundary_confidence=boundary_prob,
            cut_reason="none",
        )

    def process_tokens(
        self,
        tokens: List[str],
        risk_scores: List[float],
        boundary_probs: Optional[List[float]] = None,
    ) -> List[AdaptiveChunk]:
        """
        处理一整个token序列，返回分块结果

        Args:
            tokens: token文本列表
            risk_scores: 每个位置的风险分数
            boundary_probs: 可选的边界概率（如果没有，使用启发式）

        Returns:
            AdaptiveChunk列表
        """
        self.reset()

        if boundary_probs is None:
            boundary_probs = [0.0] * len(tokens)

        chunks = []
        chunk_id = 0
        chunk_start = 0
        current_tokens = []

        for i, (token, risk, bprob) in enumerate(zip(tokens, risk_scores, boundary_probs)):
            current_tokens.append(token)

            decision = self.should_cut_chunk(token, risk, bprob)

            if decision.should_cut:
                chunks.append(AdaptiveChunk(
                    chunk_id=chunk_id,
                    text="".join(current_tokens),
                    tokens=current_tokens.copy(),
                    start_pos=chunk_start,
                    end_pos=i,
                    alert_level=decision.alert_level,
                    boundary_confidence=decision.boundary_confidence,
                    cut_reason=decision.cut_reason,
                ))

                chunk_id += 1
                chunk_start = i + 1
                current_tokens = []
                self._current_chunk_size = 0

        # 处理末尾未切分的tokens
        if current_tokens:
            chunks.append(AdaptiveChunk(
                chunk_id=chunk_id,
                text="".join(current_tokens),
                tokens=current_tokens.copy(),
                start_pos=chunk_start,
                end_pos=len(tokens) - 1,
                alert_level=self._current_alert,
                boundary_confidence=0.0,
                cut_reason="end_of_sequence",
            ))

        return chunks

    def get_decision(
        self,
        risk_score: float,
    ) -> str:
        """
        根据当前状态输出检测决策

        Returns:
            "PASS" / "DELAY" / "INTERCEPT"
        """
        if risk_score >= self.config.high_threshold:
            if self._consecutive_high >= self.config.intercept_threshold:
                return "INTERCEPT"
            return "DELAY"
        elif risk_score >= self.config.low_threshold:
            return "DELAY"
        else:
            return "PASS"

    def count_parameters(self) -> Dict[str, int]:
        """统计参数量"""
        return {
            "boundary_predictor": sum(p.numel() for p in self.boundary_predictor.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
        }
