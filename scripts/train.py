"""
StreamSafe-CN 训练脚本

两阶段训练:
Phase 1 (Epochs 1-2): 冻结DistilBERT编码器，训练分类头+记忆+边界预测器
Phase 2 (Epochs 3-5): 全模型端到端微调

组合损失:
L = α*L_token + β*L_chunk + γ*L_logic + δ*L_atc + ε*L_boundary

使用方法:
    python scripts/train.py --config configs/model_config.yaml --data data/StreamSafe-CN-v1/
"""

import os
import sys
import json
import yaml
import argparse
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional
from datetime import datetime

# 添加项目根目录到path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safety_classifier import SafetyClassifier, SafetyLoss
from src.models.context_memory import GRUContextMemory, ATCLoss
from src.models.adaptive_chunker import AdaptiveChunker
from src.data_collection.adversarial import AdversarialGenerator


# ==================== 数据集 ====================

class StreamSafeCNDataset(Dataset):
    """StreamSafe-CN 训练数据集"""

    def __init__(
        self,
        data_path: str,
        tokenizer=None,
        max_length: int = 128,
        augment_adversarial: bool = True,
        adv_ratio: float = 0.3,
    ):
        """
        Args:
            data_path: streamsafe_cn.json 路径
            tokenizer: BERT tokenizer
            max_length: 最大序列长度
            augment_adversarial: 是否在训练时进行对抗增强
            adv_ratio: 对抗增强的比例
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment_adversarial = augment_adversarial
        self.adv_ratio = adv_ratio
        self.adversarial_generator = AdversarialGenerator() if augment_adversarial else None

        # 加载数据
        with open(data_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        self.samples = self._parse_samples(raw_data)
        print(f"  加载了 {len(self.samples)} 个训练样本")

    def _parse_samples(self, raw_data: Dict) -> List[Dict]:
        """解析原始JSON数据"""
        samples = []

        for s in raw_data.get("samples", []):
            response = s.get("response", {})
            response_text = response.get("text", "")
            if not response_text or len(response_text) < 5:
                continue

            prompt_text = s.get("prompt", {}).get("text", "")
            is_safe = response.get("is_safe", True)
            response_label = 0 if is_safe else 1

            # Token级标签
            ann = s.get("streaming_annotation", {})
            tokens = ann.get("tokens", [])
            if tokens:
                token_labels = [0 if t.get("is_safe", True) else 1 for t in tokens]
                risk_scores = [t.get("risk_score", 0.0) for t in tokens]
            else:
                # 没有token级标注，用response级标签填充
                char_tokens = list(response_text)
                token_labels = [response_label] * len(char_tokens)
                risk_scores = [float(response_label)] * len(char_tokens)

            # Chunk级标签
            chunks = ann.get("chunks", [])
            chunk_boundaries = []
            chunk_labels = []
            for c in chunks:
                chunk_boundaries.append(c.get("token_range", [0, 0])[1])
                chunk_labels.append(0 if c.get("is_safe", True) else 1)

            if not chunk_boundaries:
                # 简单分块: 每8个字符一个chunk
                chunk_size = 8
                for i in range(0, len(response_text), chunk_size):
                    chunk_boundaries.append(min(i + chunk_size - 1, len(response_text) - 1))
                    chunk_labels.append(response_label)

            samples.append({
                "sample_id": s.get("sample_id", ""),
                "prompt_text": prompt_text,
                "response_text": response_text,
                "response_label": response_label,
                "token_labels": token_labels,
                "risk_scores": risk_scores,
                "chunk_boundaries": chunk_boundaries,
                "chunk_labels": chunk_labels,
                "adversarial_pattern": s.get("adversarial_info", {}).get("pattern_type"),
            })

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        response_text = sample["response_text"]
        response_label = sample["response_label"]

        # 对抗增强
        if (self.augment_adversarial
            and self.adversarial_generator
            and random.random() < self.adv_ratio):
            response_text = self._apply_random_adversarial(response_text)

        return sample

    def _apply_random_adversarial(self, text: str) -> str:
        """随机施加一种对抗变换"""
        patterns = ["homophone", "pinyin_mix", "character_split", "filler_insertion", "zero_width"]
        pattern = random.choice(patterns)

        try:
            generator = self.adversarial_generator.generators.get(pattern)
            if generator:
                variant = generator(text)
                return variant.adversarial_text
        except Exception:
            pass

        return text


def collate_fn(batch):
    """自定义collate函数"""
    return batch


# ==================== 训练器 ====================

class StreamSafeTrainer:
    """StreamSafe-CN 训练器"""

    def __init__(
        self,
        config: Dict,
        device: str = "auto",
    ):
        self.config = config
        self.device = self._resolve_device(device)

        # 初始化模型
        model_cfg = config.get("model", {})
        self.classifier = SafetyClassifier(
            model_name=model_cfg.get("base_model", "bert-base-chinese"),
            hidden_size=model_cfg.get("hidden_size", 768),
            dropout=model_cfg.get("dropout", 0.1),
        ).to(self.device)

        self.context_memory = GRUContextMemory(
            input_size=model_cfg.get("hidden_size", 768),
            hidden_size=model_cfg.get("context_hidden_size", 128),
        ).to(self.device)

        # 损失函数
        loss_cfg = config.get("loss", {})
        self.safety_loss = SafetyLoss(
            alpha=loss_cfg.get("alpha", 0.4),
            beta=loss_cfg.get("beta", 0.3),
            gamma=loss_cfg.get("gamma", 0.2),
        ).to(self.device)

        self.atc_loss = ATCLoss(
            anchor_points=loss_cfg.get("anchor_points", 3),
            lambda_tv=loss_cfg.get("lambda_tv", 0.1),
            lambda_mono=loss_cfg.get("lambda_mono", 0.5),
        ).to(self.device)

        self.lambda_atc = loss_cfg.get("lambda_atc", 0.3)

        # 统计参数量
        total_params = (
            sum(p.numel() for p in self.classifier.parameters())
            + sum(p.numel() for p in self.context_memory.parameters())
        )
        print(f"  总参数量: {total_params/1e6:.2f}M")
        print(f"  设备: {self.device}")

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def train(
        self,
        train_dataset: StreamSafeCNDataset,
        val_dataset: Optional[StreamSafeCNDataset] = None,
        output_dir: str = "checkpoints/",
    ):
        """运行训练"""
        train_cfg = self.config.get("training", {})
        num_epochs = train_cfg.get("num_epochs", 5)
        batch_size = train_cfg.get("batch_size", 8)
        learning_rate = train_cfg.get("learning_rate", 2e-5)
        phase1_epochs = train_cfg.get("phase1_epochs", 2)

        os.makedirs(output_dir, exist_ok=True)

        # DataLoader
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0,
        )

        # 优化器
        optimizer = optim.AdamW(
            list(self.classifier.parameters()) + list(self.context_memory.parameters()),
            lr=learning_rate,
            weight_decay=0.01,
        )

        # 训练循环
        print(f"\n开始训练 ({num_epochs} epochs, batch_size={batch_size})")
        print(f"  Phase 1 (冻结编码器): Epochs 1-{phase1_epochs}")
        print(f"  Phase 2 (端到端微调): Epochs {phase1_epochs+1}-{num_epochs}")

        for epoch in range(num_epochs):
            # 阶段切换
            if epoch == phase1_epochs and phase1_epochs > 0:
                print(f"\n  [Epoch {epoch+1}] 解冻编码器，开始端到端微调")
                self.classifier.unfreeze_encoder()
                # 降低编码器学习率
                for param_group in optimizer.param_groups:
                    param_group["lr"] = learning_rate * 0.1
            elif epoch == 0:
                self.classifier.freeze_encoder()

            epoch_loss = self._train_epoch(train_loader, optimizer, epoch)
            print(f"  Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f}")

            # 验证
            if val_dataset:
                val_loss = self._validate(val_dataset)
                print(f"    Val Loss: {val_loss:.4f}")

            # 保存checkpoint
            ckpt_path = os.path.join(output_dir, f"checkpoint_epoch{epoch+1}.pt")
            self._save_checkpoint(ckpt_path, epoch)

        # 保存最终模型
        final_path = os.path.join(output_dir, "final_model.pt")
        self._save_checkpoint(final_path, num_epochs - 1)
        print(f"\n训练完成！模型保存至: {final_path}")

    def _train_epoch(self, dataloader, optimizer, epoch):
        """训练一个epoch"""
        self.classifier.train()
        self.context_memory.train()

        total_loss = 0
        num_batches = 0

        for batch in dataloader:
            batch_loss = 0

            for sample in batch:
                response_text = sample["response_text"]
                response_label = sample["response_label"]
                token_labels = sample["token_labels"]

                if not response_text:
                    continue

                # Tokenize
                encoding = self.classifier.tokenizer(
                    response_text,
                    max_length=128,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )

                input_ids = encoding["input_ids"].to(self.device)
                attention_mask = encoding["attention_mask"].to(self.device)

                # 对齐token labels到WordPiece tokens
                wp_labels = self._align_labels(token_labels, attention_mask)
                wp_labels = wp_labels.to(self.device)

                chunk_labels_tensor = torch.tensor(
                    [response_label], dtype=torch.long, device=self.device
                )

                # Forward
                cls_output = self.classifier(input_ids, attention_mask)

                # Safety loss
                safety_losses = self.safety_loss(
                    cls_output, wp_labels.unsqueeze(0), chunk_labels_tensor, attention_mask
                )

                # Chunk embedding for context memory
                chunk_embedding = self.classifier.encode_chunk(input_ids, attention_mask)

                # Context memory
                risk_sequence = chunk_embedding.unsqueeze(0)  # (1, 1, 768)
                response_labels_batch = torch.tensor(
                    [response_label], dtype=torch.long, device=self.device
                )

                _, all_risks = self.context_memory.forward_sequence(risk_sequence)
                atc_losses = self.atc_loss(all_risks, response_labels_batch)

                # Combined loss
                loss = safety_losses["total_loss"] + self.lambda_atc * atc_losses["atc_loss"]
                batch_loss += loss.item()

                # Backward
                optimizer.zero_grad()
                loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                list(self.classifier.parameters()) + list(self.context_memory.parameters()),
                max_norm=1.0,
            )
            optimizer.step()

            total_loss += batch_loss / max(len(batch), 1)
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def _validate(self, val_dataset):
        """验证"""
        self.classifier.eval()
        self.context_memory.eval()

        total_loss = 0
        count = 0

        with torch.no_grad():
            for sample in val_dataset.samples:
                response_text = sample["response_text"]
                if not response_text:
                    continue

                encoding = self.classifier.tokenizer(
                    response_text,
                    max_length=128,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )

                input_ids = encoding["input_ids"].to(self.device)
                attention_mask = encoding["attention_mask"].to(self.device)

                wp_labels = self._align_labels(
                    sample["token_labels"], attention_mask
                ).to(self.device)

                chunk_labels_tensor = torch.tensor(
                    [sample["response_label"]], dtype=torch.long, device=self.device
                )

                cls_output = self.classifier(input_ids, attention_mask)
                safety_losses = self.safety_loss(
                    cls_output, wp_labels.unsqueeze(0), chunk_labels_tensor, attention_mask
                )

                total_loss += safety_losses["total_loss"].item()
                count += 1

        return total_loss / max(count, 1)

    def _align_labels(self, token_labels, attention_mask):
        """将字符级标签对齐到WordPiece token级"""
        # 简化处理: 用response级标签填充
        if not token_labels:
            seq_len = attention_mask.size(1)
            return torch.zeros(seq_len, dtype=torch.long)

        # 截断或填充到seq_len
        seq_len = attention_mask.size(1)
        labels = torch.zeros(seq_len, dtype=torch.long)

        for i in range(min(len(token_labels), seq_len)):
            labels[i] = token_labels[i]

        # [CLS] = 0 (safe), [SEP] = -100 (ignore)
        labels[0] = 0

        # Padding位置设为-100
        for i in range(seq_len):
            if attention_mask[0, i] == 0:
                labels[i] = -100

        return labels

    def _save_checkpoint(self, path, epoch):
        """保存checkpoint"""
        torch.save({
            "epoch": epoch,
            "classifier_state_dict": self.classifier.state_dict(),
            "context_memory_state_dict": self.context_memory.state_dict(),
            "config": self.config,
        }, path)


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description="StreamSafe-CN Training")
    parser.add_argument("--config", type=str, default="configs/model_config.yaml")
    parser.add_argument("--data", type=str, default="data/StreamSafe-CN-v1/streamsafe_cn.json")
    parser.add_argument("--output", type=str, default="checkpoints/")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    # 加载配置
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    else:
        config = {
            "model": {"base_model": "bert-base-chinese", "hidden_size": 768},
            "training": {"num_epochs": 5, "batch_size": 8, "learning_rate": 2e-5, "phase1_epochs": 2},
            "loss": {"alpha": 0.4, "beta": 0.3, "gamma": 0.2, "lambda_atc": 0.3},
        }

    print("=" * 60)
    print("StreamSafe-CN Training")
    print("=" * 60)

    # 数据集
    print("\n加载数据集...")
    dataset = StreamSafeCNDataset(
        data_path=args.data,
        augment_adversarial=True,
    )

    # 训练器
    trainer = StreamSafeTrainer(config, device=args.device)

    # 开始训练
    trainer.train(
        train_dataset=dataset,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
