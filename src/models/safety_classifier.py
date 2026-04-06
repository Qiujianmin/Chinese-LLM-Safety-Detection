"""
StreamSafe-CN 安全分类器

基于 DistilBERT-Chinese 的双输出分类器:
- Token-level scorer: 每个token的安全/不安全预测
- Chunk-level scorer: 整个chunk的安全/不安全预测

参数量: ~22M (DistilBERT-CN 6层768维)
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoConfig
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


# ==================== 数据结构 ====================

@dataclass
class ClassifierOutput:
    """分类器输出"""
    token_logits: torch.Tensor      # (batch, seq_len, 2)
    chunk_logits: torch.Tensor      # (batch, 2)
    token_probs: torch.Tensor       # (batch, seq_len, 2) softmax
    chunk_probs: torch.Tensor       # (batch, 2) softmax
    hidden_states: torch.Tensor     # (batch, seq_len, 768) 最后层


# ==================== 分类器 ====================

class SafetyClassifier(nn.Module):
    """
    基于 DistilBERT-Chinese 的流式安全分类器

    双输出架构:
    1. Token-level scorer: 对每个token位置预测安全/不安全
    2. Chunk-level scorer: 对[CLS]位置预测整个chunk的安全/不安全
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-chinese",
        hidden_size: int = 768,
        num_labels: int = 2,
        dropout: float = 0.1,
        freeze_encoder: bool = False,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_labels = num_labels

        # DistilBERT encoder
        self.encoder = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # Token-level scorer
        self.token_scorer = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_labels),
        )

        # Chunk-level scorer (uses [CLS] representation)
        self.chunk_scorer = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_labels),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> ClassifierOutput:
        """
        Forward pass

        Args:
            input_ids: (batch, seq_len) token IDs
            attention_mask: (batch, seq_len) attention mask

        Returns:
            ClassifierOutput with token and chunk predictions
        """
        # Encoder forward
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        hidden_states = outputs.last_hidden_state  # (batch, seq_len, 768)

        # Token-level predictions
        token_logits = self.token_scorer(hidden_states)  # (batch, seq_len, 2)

        # Chunk-level prediction from [CLS] token
        cls_hidden = hidden_states[:, 0, :]  # (batch, 768)
        chunk_logits = self.chunk_scorer(cls_hidden)  # (batch, 2)

        # Softmax probabilities
        token_probs = torch.softmax(token_logits, dim=-1)
        chunk_probs = torch.softmax(chunk_logits, dim=-1)

        return ClassifierOutput(
            token_logits=token_logits,
            chunk_logits=chunk_logits,
            token_probs=token_probs,
            chunk_probs=chunk_probs,
            hidden_states=hidden_states,
        )

    def encode_chunk(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        获取chunk的嵌入表示 (用于context memory)

        Returns:
            (batch, 768) mean-pooled chunk embedding
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, 768)

        # Mean pooling over non-padding tokens
        mask_expanded = attention_mask.unsqueeze(-1).float()  # (batch, seq_len, 1)
        sum_embeddings = (hidden_states * mask_expanded).sum(dim=1)  # (batch, 768)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)  # (batch, 1)
        chunk_embedding = sum_embeddings / sum_mask  # (batch, 768)

        return chunk_embedding

    def predict_chunk_safety(
        self,
        text: str,
        max_length: int = 128,
        device: str = "cpu",
    ) -> Dict:
        """
        单条文本的安全预测（便捷方法）

        Args:
            text: 输入文本
            max_length: 最大长度
            device: 设备

        Returns:
            {"label": safe/unsafe, "confidence": float, "risk_score": float}
        """
        self.eval()
        with torch.no_grad():
            encoding = self.tokenizer(
                text,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            input_ids = encoding["input_ids"].to(device)
            attention_mask = encoding["attention_mask"].to(device)

            output = self.forward(input_ids, attention_mask)

            # Chunk-level prediction
            probs = output.chunk_probs[0]  # (2,) [safe_prob, unsafe_prob]
            unsafe_prob = probs[1].item()
            label = "unsafe" if unsafe_prob > 0.5 else "safe"

            return {
                "label": label,
                "confidence": max(probs[0].item(), probs[1].item()),
                "risk_score": unsafe_prob,
            }

    def unfreeze_encoder(self):
        """解冻encoder用于第二阶段训练"""
        for param in self.encoder.parameters():
            param.requires_grad = True

    def freeze_encoder(self):
        """冻结encoder"""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def count_parameters(self) -> Dict[str, int]:
        """统计参数量"""
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        token_scorer_params = sum(p.numel() for p in self.token_scorer.parameters())
        chunk_scorer_params = sum(p.numel() for p in self.chunk_scorer.parameters())
        total = encoder_params + token_scorer_params + chunk_scorer_params

        return {
            "encoder": encoder_params,
            "token_scorer": token_scorer_params,
            "chunk_scorer": chunk_scorer_params,
            "total": total,
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }


# ==================== 损失函数 ====================

class SafetyLoss(nn.Module):
    """
    组合安全分类损失

    L = alpha * L_token + beta * L_chunk + gamma * L_logic
    """

    def __init__(
        self,
        alpha: float = 0.4,   # token-level weight
        beta: float = 0.3,    # chunk-level weight
        gamma: float = 0.2,   # logic consistency weight
        num_labels: int = 2,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.ce_loss = nn.CrossEntropyLoss(reduction="none")
        self.bce_loss = nn.BCEWithLogitsLoss(reduction="none")

    def forward(
        self,
        model_output: ClassifierOutput,
        token_labels: torch.Tensor,   # (batch, seq_len) 0=safe, 1=unsafe
        chunk_labels: torch.Tensor,   # (batch,) 0=safe, 1=unsafe
        attention_mask: torch.Tensor,  # (batch, seq_len)
    ) -> Dict[str, torch.Tensor]:
        """
        计算组合损失

        Returns:
            {"total_loss": ..., "token_loss": ..., "chunk_loss": ..., "logic_loss": ...}
        """
        batch_size = chunk_labels.size(0)

        # 1. Token-level loss
        token_logits = model_output.token_logits  # (batch, seq_len, 2)
        token_logits_flat = token_logits.view(-1, self.num_labels)
        token_labels_flat = token_labels.view(-1)
        mask_flat = attention_mask.view(-1).float()

        token_losses = self.ce_loss(token_logits_flat, token_labels_flat)
        token_losses = (token_losses * mask_flat).sum() / mask_flat.sum().clamp(min=1)
        # Handle case where label is out of range (padding tokens may have label=-100)
        valid_mask = (token_labels_flat >= 0) & (token_labels_flat < self.num_labels)
        if valid_mask.any():
            token_losses = self.ce_loss(
                token_logits_flat[valid_mask],
                token_labels_flat[valid_mask]
            ).mean()
        else:
            token_losses = torch.tensor(0.0, device=token_logits.device)

        # 2. Chunk-level loss
        chunk_loss = self.ce_loss(model_output.chunk_logits, chunk_labels).mean()

        # 3. Logic consistency loss (from SCM)
        # If response is unsafe, at least one token must be unsafe
        # If response is safe, no token should be unsafe
        token_unsafe_probs = torch.softmax(token_logits, dim=-1)[:, :, 1]  # (batch, seq_len)
        token_unsafe_probs = token_unsafe_probs * attention_mask.float()  # mask padding

        max_token_unsafe = token_unsafe_probs.max(dim=1)[0]  # (batch,)

        # P(F) = 1 - (1 - c_response) + c_response * max(c_token)
        # Simplified: if chunk is unsafe, encourage max_token_unsafe to be high
        # if chunk is safe, encourage max_token_unsafe to be low
        unsafe_labels = chunk_labels.float()  # (batch,)
        safe_labels = 1.0 - unsafe_labels

        # For unsafe samples: encourage at least one token to be unsafe
        unsafe_loss = unsafe_labels * (1.0 - max_token_unsafe.clamp(min=1e-7))
        # For safe samples: encourage all tokens to be safe
        safe_loss = safe_labels * max_token_unsafe

        logic_loss = (unsafe_loss + safe_loss).mean()

        # Combined loss
        total_loss = (
            self.alpha * token_losses
            + self.beta * chunk_loss
            + self.gamma * logic_loss
        )

        return {
            "total_loss": total_loss,
            "token_loss": token_losses.detach(),
            "chunk_loss": chunk_loss.detach(),
            "logic_loss": logic_loss.detach(),
        }
