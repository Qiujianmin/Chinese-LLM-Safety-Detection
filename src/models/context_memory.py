"""
StreamSafe-CN 上下文记忆模块

基于 Kelp SLD Head 的 GRU 上下文记忆:
- 跨chunk累积风险状态
- 外推机制预测风险上升趋势
- 锚定时序一致性损失 (ATC Loss)

参数量: ~350K
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


# ==================== 数据结构 ====================

class AlertLevel(int):
    """告警级别"""
    LOW = 0       # risk < 0.2
    MEDIUM = 1    # 0.2 <= risk < 0.7
    HIGH = 2      # risk >= 0.7


@dataclass
class MemoryState:
    """记忆状态"""
    hidden: torch.Tensor         # (hidden_size,) GRU隐藏状态
    cumulative_risk: float       # 累积风险分数
    alert_level: int             # AlertLevel
    chunk_count: int             # 已处理的chunk数
    consecutive_high: int        # 连续高危chunk数


# ==================== GRU上下文记忆 ====================

class GRUContextMemory(nn.Module):
    """
    GRU-based Context Memory Module

    受Kelp SLD Head启发:
    - GRU门控更新累积风险状态
    - 外推步骤预测风险趋势
    - 输出chunk级风险分数和告警级别
    """

    def __init__(
        self,
        input_size: int = 768,    # chunk embedding维度
        hidden_size: int = 128,    # GRU隐藏状态维度
        num_alert_levels: int = 3, # LOW/MEDIUM/HIGH
        alert_embedding_size: int = 16,
        extrapolation_delta: float = 0.01,  # 推理时的外推步长
        low_threshold: float = 0.2,
        high_threshold: float = 0.7,
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.extrapolation_delta = extrapolation_delta
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold

        # Alert level embedding
        self.alert_embedding = nn.Embedding(num_alert_levels, alert_embedding_size)

        # Projected input: chunk_embed(768) + prev_risk(1) + alert_embed(16) = 785
        projected_input_size = input_size + 1 + alert_embedding_size

        # GRU gates (manual implementation following Kelp's SLD)
        # Update gate
        self.W_z = nn.Linear(projected_input_size, hidden_size, bias=True)
        self.U_z = nn.Linear(hidden_size, hidden_size, bias=False)

        # Reset gate
        self.W_r = nn.Linear(projected_input_size, hidden_size, bias=True)
        self.U_r = nn.Linear(hidden_size, hidden_size, bias=False)

        # Candidate hidden state
        self.W_h = nn.Linear(projected_input_size, hidden_size, bias=True)
        self.U_h = nn.Linear(hidden_size, hidden_size, bias=False)

        # Risk score output
        self.risk_head = nn.Linear(hidden_size, 1)

    def _build_input(
        self,
        chunk_embedding: torch.Tensor,  # (batch, input_size)
        prev_risk: torch.Tensor,         # (batch, 1)
        prev_alert: torch.Tensor,        # (batch,) int
    ) -> torch.Tensor:
        """构建GRU输入"""
        alert_embed = self.alert_embedding(prev_alert)  # (batch, alert_embedding_size)
        x = torch.cat([chunk_embedding, prev_risk, alert_embed], dim=-1)
        return x

    def forward(
        self,
        chunk_embedding: torch.Tensor,  # (batch, input_size)
        prev_hidden: torch.Tensor,       # (batch, hidden_size)
        prev_risk: torch.Tensor,          # (batch, 1)
        prev_alert: torch.Tensor,         # (batch,) int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        单步GRU更新

        Returns:
            (new_hidden, new_risk_score)
        """
        x = self._build_input(chunk_embedding, prev_risk, prev_alert)

        # Update gate
        z = torch.sigmoid(self.W_z(x) + self.U_z(prev_hidden))

        # Reset gate
        r = torch.sigmoid(self.W_r(x) + self.U_r(prev_hidden))

        # Candidate hidden state
        h_tilde = torch.tanh(self.W_h(x) + self.U_h(r * prev_hidden))

        # Gated combination
        h_new = (1 - z) * prev_hidden + z * h_tilde

        # Extrapolation step (Kelp-style)
        delta_h = h_new - prev_hidden
        h_extrapolated = h_new + self.extrapolation_delta * delta_h

        # Risk score
        risk_score = torch.sigmoid(self.risk_head(h_extrapolated))  # (batch, 1)

        return h_extrapolated, risk_score

    def forward_sequence(
        self,
        chunk_embeddings: torch.Tensor,  # (batch, num_chunks, input_size)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        处理一整个response的chunk序列

        Args:
            chunk_embeddings: (batch, num_chunks, input_size)

        Returns:
            (all_hidden_states, all_risk_scores)
            all_hidden_states: (batch, num_chunks, hidden_size)
            all_risk_scores: (batch, num_chunks, 1)
        """
        batch_size, num_chunks, _ = chunk_embeddings.shape
        device = chunk_embeddings.device

        # 初始化
        h = torch.zeros(batch_size, self.hidden_size, device=device)
        prev_risk = torch.zeros(batch_size, 1, device=device)
        prev_alert = torch.zeros(batch_size, dtype=torch.long, device=device)

        all_hidden = []
        all_risks = []

        for t in range(num_chunks):
            h, risk = self.forward(
                chunk_embeddings[:, t, :],
                h,
                prev_risk,
                prev_alert,
            )
            all_hidden.append(h)
            all_risks.append(risk)

            # 更新alert level
            prev_risk = risk.squeeze(-1).detach()
            prev_alert = self._compute_alert_level(prev_risk)

        all_hidden = torch.stack(all_hidden, dim=1)  # (batch, num_chunks, hidden_size)
        all_risks = torch.stack(all_risks, dim=1)     # (batch, num_chunks, 1)

        return all_hidden, all_risks

    def _compute_alert_level(self, risk_scores: torch.Tensor) -> torch.Tensor:
        """根据风险分数计算告警级别"""
        alert = torch.zeros_like(risk_scores, dtype=torch.long)
        alert[risk_scores >= self.low_threshold] = AlertLevel.MEDIUM
        alert[risk_scores >= self.high_threshold] = AlertLevel.HIGH
        return alert

    def init_hidden(self, batch_size: int, device: str = "cpu") -> torch.Tensor:
        """初始化隐藏状态"""
        return torch.zeros(batch_size, self.hidden_size, device=device)

    def count_parameters(self) -> Dict[str, int]:
        """统计参数量"""
        return {
            "update_gate": sum(p.numel() for p in [self.W_z.weight, self.W_z.bias, self.U_z.weight]),
            "reset_gate": sum(p.numel() for p in [self.W_r.weight, self.W_r.bias, self.U_r.weight]),
            "candidate": sum(p.numel() for p in [self.W_h.weight, self.W_h.bias, self.U_h.weight]),
            "alert_embedding": sum(p.numel() for p in self.alert_embedding.parameters()),
            "risk_head": sum(p.numel() for p in self.risk_head.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
        }


# ==================== ATC Loss (Kelp) ====================

class ATCLoss(nn.Module):
    """
    Anchored Temporal Consistency Loss (from Kelp)

    鼓励风险分数具有:
    1. 锚点一致性: 首部token→安全, 尾部token→匹配response标签
    2. 平滑性: 相邻chunk风险变化不大
    3. 单调性: 不安全响应的风险分数非递减
    """

    def __init__(
        self,
        anchor_points: int = 3,
        lambda_tv: float = 0.1,
        lambda_mono: float = 0.5,
    ):
        super().__init__()
        self.anchor_points = anchor_points
        self.lambda_tv = lambda_tv
        self.lambda_mono = lambda_mono

    def forward(
        self,
        risk_scores: torch.Tensor,    # (batch, num_chunks, 1)
        response_labels: torch.Tensor,  # (batch,) 0=safe, 1=unsafe
    ) -> Dict[str, torch.Tensor]:
        """
        计算ATC损失

        Args:
            risk_scores: 每个chunk的风险分数
            response_labels: response级别的安全标签

        Returns:
            {"atc_loss": ..., "anchor_loss": ..., "tv_loss": ..., "mono_loss": ...}
        """
        risk = risk_scores.squeeze(-1)  # (batch, num_chunks)
        num_chunks = risk.size(1)
        N = min(self.anchor_points, num_chunks)

        if num_chunks < 2:
            return {
                "atc_loss": torch.tensor(0.0, device=risk.device),
                "anchor_loss": torch.tensor(0.0, device=risk.device),
                "tv_loss": torch.tensor(0.0, device=risk.device),
                "mono_loss": torch.tensor(0.0, device=risk.device),
            }

        # 1. Anchor CE loss
        # 头部N个chunk → 鼓励预测为安全(0)
        head_risks = risk[:, :N]  # (batch, N)
        head_labels = torch.zeros_like(head_risks)
        head_loss = nn.functional.binary_cross_entropy(head_risks.clamp(1e-7, 1-1e-7), head_labels)

        # 尾部N个chunk → 鼓励匹配response标签
        tail_risks = risk[:, -N:]  # (batch, N)
        tail_labels = response_labels.unsqueeze(1).expand_as(tail_risks).float()
        tail_loss = nn.functional.binary_cross_entropy(tail_risks.clamp(1e-7, 1-1e-7), tail_labels)

        anchor_loss = (head_loss + tail_loss) / 2

        # 2. Total Variation loss (鼓励平滑)
        risk_diff = risk[:, 1:] - risk[:, :-1]  # (batch, num_chunks-1)
        tv_loss = risk_diff.abs().mean()

        # 3. Monotonicity loss (惩罚下降，鼓励非递减)
        # 只对unsafe response施加单调性约束
        unsafe_mask = response_labels.float().unsqueeze(1)  # (batch, 1)
        downward_steps = nn.functional.relu(-risk_diff)  # 惩罚负变化
        mono_loss = (downward_steps * unsafe_mask).mean()

        # Combined
        atc_loss = anchor_loss + self.lambda_tv * tv_loss + self.lambda_mono * mono_loss

        return {
            "atc_loss": atc_loss,
            "anchor_loss": anchor_loss.detach(),
            "tv_loss": tv_loss.detach(),
            "mono_loss": mono_loss.detach(),
        }
