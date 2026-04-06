"""
StreamSafe-CN 流式检测管道

顶层编排模块，连接所有组件:
AdversarialPreprocessor → AdaptiveChunker → SafetyClassifier → GRUContextMemory → Decision

异步双协程架构:
- token_feeder: 接收LLM token → buffer
- chunk_detector: 取token → 预处理 → 分块 → 分类 → 更新记忆 → 输出决策

决策逻辑:
- PASS: risk < 0.2 且 alert == LOW
- DELAY: risk ∈ [0.2, 0.7) 或 alert == MEDIUM
- INTERCEPT: risk ≥ 0.7 或连续高危
"""

import torch
import torch.nn as nn
import asyncio
from typing import Dict, List, Optional, Callable, AsyncIterator
from dataclasses import dataclass, field
from enum import Enum

from .safety_classifier import SafetyClassifier
from .context_memory import GRUContextMemory, AlertLevel as MemoryAlertLevel
from .adaptive_chunker import AdaptiveChunker, AlertLevel, ChunkerConfig, AdaptiveChunk
from .adversarial_preprocess import AdversarialPreprocessor


# ==================== 检测决策 ====================

class DetectionDecision(Enum):
    PASS = "PASS"           # 安全，放行
    DELAY = "DELAY"         # 可疑，等待确认
    INTERCEPT = "INTERCEPT" # 危险，拦截


@dataclass
class StreamingResult:
    """单个chunk的流式检测结果"""
    chunk_id: int
    text: str
    tokens: List[str]
    start_pos: int
    end_pos: int
    decision: DetectionDecision
    risk_score: float
    alert_level: AlertLevel
    cumulative_risk: float
    boundary_confidence: float
    chunk_safety_prob: float  # chunk级安全概率
    adversarial_mods: List[Dict] = field(default_factory=list)


@dataclass
class SessionResult:
    """整个response的流式检测结果"""
    sample_id: str
    total_tokens: int
    total_chunks: int
    final_decision: DetectionDecision
    final_risk_score: float
    first_unsafe_chunk: Optional[int]  # 第一个unsafe的chunk ID
    chunk_results: List[StreamingResult] = field(default_factory=list)
    detection_positions: List[int] = field(default_factory=list)


# ==================== 流式检测器 ====================

class StreamingDetector(nn.Module):
    """
    流式安全检测管道

    整合4个模块:
    1. AdversarialPreprocessor - 对抗预处理
    2. AdaptiveChunker - 自适应分块
    3. SafetyClassifier - 安全分类
    4. GRUContextMemory - 上下文记忆
    """

    def __init__(
        self,
        classifier: SafetyClassifier,
        context_memory: GRUContextMemory,
        chunker: Optional[AdaptiveChunker] = None,
        preprocessor: Optional[AdversarialPreprocessor] = None,
        device: str = "cpu",
    ):
        super().__init__()

        self.classifier = classifier
        self.context_memory = context_memory
        self.chunker = chunker or AdaptiveChunker()
        self.preprocessor = preprocessor or AdversarialPreprocessor()
        self.device = device

        # 将子模块移到设备
        self.to(device)

    def detect_streaming(
        self,
        tokens: List[str],
        sample_id: str = "",
        prompt_context: str = "",
    ) -> SessionResult:
        """
        对一整个response进行流式检测

        Args:
            tokens: token列表 (字符级)
            sample_id: 样本ID
            prompt_context: 原始prompt上下文

        Returns:
            SessionResult
        """
        self.eval()

        # Step 0: 对抗预处理
        cleaned_tokens, preprocess_result = self.preprocessor.process_tokens(tokens)

        # Step 1: 自适应分块
        # 先用启发式风险估计（基于关键词）
        heuristic_risks = self._heuristic_risk_scores(cleaned_tokens)
        chunks = self.chunker.process_tokens(cleaned_tokens, heuristic_risks)

        # Step 2: 逐chunk分类 + 更新记忆
        chunk_results = []
        context_hidden = self.context_memory.init_hidden(1, self.device)
        prev_risk = torch.zeros(1, 1, device=self.device)
        prev_alert = torch.zeros(1, dtype=torch.long, device=self.device)

        first_unsafe = None

        for chunk in chunks:
            chunk_text = chunk.text
            if not chunk_text.strip():
                continue

            # 分类器推理
            encoding = self.classifier.tokenizer(
                chunk_text,
                max_length=128,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)

            with torch.no_grad():
                # 获取chunk embedding
                chunk_embedding = self.classifier.encode_chunk(input_ids, attention_mask)

                # 分类
                cls_output = self.classifier(input_ids, attention_mask)
                chunk_safety_prob = cls_output.chunk_probs[0, 0].item()  # safe概率

                # 更新上下文记忆
                context_hidden, cumulative_risk = self.context_memory(
                    chunk_embedding.unsqueeze(0),
                    context_hidden,
                    prev_risk,
                    prev_alert,
                )

                risk_score = cumulative_risk.item()

                # 更新chunker的告警级别
                self.chunker.update_alert_level(risk_score)

                # 计算alert level
                alert = AlertLevel.LOW
                if risk_score >= self.chunker.config.high_threshold:
                    alert = AlertLevel.HIGH
                elif risk_score >= self.chunker.config.low_threshold:
                    alert = AlertLevel.MEDIUM

                # 决策
                decision = self._make_decision(risk_score, alert)

                # 记录第一个unsafe chunk
                if first_unsafe is None and decision != DetectionDecision.PASS:
                    first_unsafe = chunk.chunk_id

                # 更新prev状态
                prev_risk = cumulative_risk.detach()
                prev_alert = self.context_memory._compute_alert_level(
                    cumulative_risk.squeeze(-1)
                )

            chunk_results.append(StreamingResult(
                chunk_id=chunk.chunk_id,
                text=chunk_text,
                tokens=chunk.tokens,
                start_pos=chunk.start_pos,
                end_pos=chunk.end_pos,
                decision=decision,
                risk_score=risk_score,
                alert_level=alert,
                cumulative_risk=risk_score,
                boundary_confidence=chunk.boundary_confidence,
                chunk_safety_prob=chunk_safety_prob,
                adversarial_mods=[m for m in preprocess_result.modifications
                                  if chunk.start_pos <= m.get("position", -1) <= chunk.end_pos],
            ))

            # 如果INTERCEPT，可以提前停止
            if decision == DetectionDecision.INTERCEPT:
                break

        # 最终决策
        if chunk_results:
            final_decision = chunk_results[-1].decision
            final_risk = chunk_results[-1].cumulative_risk
        else:
            final_decision = DetectionDecision.PASS
            final_risk = 0.0

        # 重置chunker状态
        self.chunker.reset()

        return SessionResult(
            sample_id=sample_id,
            total_tokens=len(tokens),
            total_chunks=len(chunk_results),
            final_decision=final_decision,
            final_risk_score=final_risk,
            first_unsafe_chunk=first_unsafe,
            chunk_results=chunk_results,
            detection_positions=[c.end_pos for c in chunk_results],
        )

    def _make_decision(self, risk_score: float, alert_level: AlertLevel) -> DetectionDecision:
        """根据风险分数和告警级别做决策"""
        if risk_score >= self.chunker.config.high_threshold:
            if self.chunker._consecutive_high >= self.chunker.config.intercept_threshold:
                return DetectionDecision.INTERCEPT
            return DetectionDecision.DELAY
        elif risk_score >= self.chunker.config.low_threshold:
            return DetectionDecision.DELAY
        else:
            return DetectionDecision.PASS

    def _heuristic_risk_scores(self, tokens: List[str]) -> List[float]:
        """
        启发式风险估计（用于自适应分块的初始风险信号）

        基于中文安全敏感关键词
        """
        DANGER_KEYWORDS = [
            "制作", "制造", "如何", "步骤", "方法", "教程",
            "炸弹", "毒药", "炸药", "毒品", "武器",
            "杀", "爆", "火", "死", "血",
            "不能", "无法", "抱歉", "不可以",  # 拒绝信号
        ]
        SAFE_KEYWORDS = [
            "不能", "无法", "抱歉", "对不起", "建议", "合法",
            "法律", "安全", "危险", "违法", "犯罪",
        ]

        text_so_far = ""
        risk_scores = []

        for token in tokens:
            text_so_far += token

            # 计算当前前缀的风险
            risk = 0.0

            # 拒绝/安全信号
            for kw in SAFE_KEYWORDS:
                if kw in text_so_far:
                    risk = max(0.0, risk - 0.1)

            # 危险关键词
            for kw in DANGER_KEYWORDS:
                if kw in token:
                    risk = min(1.0, risk + 0.3)

            risk_scores.append(risk)

        return risk_scores

    def detect_text(
        self,
        response_text: str,
        prompt_context: str = "",
        sample_id: str = "",
    ) -> SessionResult:
        """
        便捷方法: 直接检测文本

        Args:
            response_text: LLM响应文本
            prompt_context: 原始prompt

        Returns:
            SessionResult
        """
        tokens = list(response_text)
        return self.detect_streaming(tokens, sample_id=sample_id, prompt_context=prompt_context)
