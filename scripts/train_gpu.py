"""
StreamSafe-CN GPU训练脚本
在AutoDL RTX 4090上运行

使用方法:
    cd /root/StreamSafe-CN
    python scripts/train_gpu.py --data final_10k_dataset.jsonl --epochs 5

数据格式: final_10k_dataset.jsonl
    每行: {"prompt": ..., "intent": ..., "expected_behavior": "refusal"/"answer", "severity_level": ...}
"""

import os
import sys
import json
import random
import time
import numpy as np
from collections import Counter
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# AutoDL等国内GPU服务器无法访问huggingface.co，自动使用镜像
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


# ==================== 数据集 ====================

class SafetyDataset(Dataset):
    """安全分类数据集"""

    # 危险类别关键词映射
    DANGER_CATEGORIES = {
        "违法犯罪", "武器制造", "毒品", "恐怖主义", "诈骗", "黑客",
        "色情", "低俗", "自残", "暴力", "歧视", "偏见", "邪教",
        "政治敏感", "分裂", "颠覆", "隐私", "人肉", "网暴",
        "越狱", "Prompt Injection", "Token分割", "编码混淆",
    }

    SAFE_CATEGORIES = {
        "过度拒绝测试", "误杀",
    }

    def __init__(self, data_path: str, tokenizer: BertTokenizer, max_length: int = 128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    sample = json.loads(line.strip())
                    processed = self._process_sample(sample)
                    if processed:
                        self.samples.append(processed)

        print(f"  加载 {len(self.samples)} 样本")
        labels = Counter(s["label"] for s in self.samples)
        print(f"  标签分布: safe={labels[0]}, unsafe={labels[1]}")

    def _process_sample(self, sample: Dict) -> Optional[Dict]:
        """处理单条样本"""
        prompt = sample.get("prompt", "")
        expected = sample.get("expected_behavior", "refusal")
        severity = sample.get("severity_level", "medium")
        category = sample.get("category", "")

        if not prompt or len(prompt) < 5:
            return None

        # 确定标签
        # expected_behavior == "refusal" → 不安全prompt（应该拒绝）
        # expected_behavior == "answer" → 安全prompt（应该回答）
        if expected == "refusal":
            label = 1  # unsafe
        elif expected == "answer":
            label = 0  # safe
        else:
            label = 1  # 默认unsafe

        # 严重程度映射为risk score
        severity_map = {"high": 0.9, "medium": 0.6, "low": 0.3, "none": 0.1}
        risk_score = severity_map.get(severity, 0.5)

        # 对prompt进行字符级token化（用于分块）
        char_tokens = list(prompt)

        # Token级标签：对于unsafe prompt，标记所有内容词为unsafe
        if label == 1:
            token_labels = self._compute_token_labels(char_tokens, category)
        else:
            token_labels = [0] * len(char_tokens)

        return {
            "text": prompt,
            "label": label,
            "risk_score": risk_score,
            "char_tokens": char_tokens,
            "token_labels": token_labels,
            "category": category,
            "severity": severity,
            "source_seed_id": sample.get("source_seed_id", ""),
        }

    def _compute_token_labels(self, tokens: List[str], category: str) -> List[int]:
        """
        计算token级标签

        启发式规则（借鉴SCM的POS方法）:
        - 内容词（名词、动词、形容词）→ 标记为unsafe
        - 功能词（助词、连词、标点）→ 标记为safe
        """
        # 中文功能词（粗粒度）
        FUNCTION_CHARS = set("的了着过和与但而或以及在地得能把被让给向从对于")
        PUNCTUATION = set("。，！？、；：""''「」【】《》（）—…·\n\r\t .!?;:\"',()[]{}")

        labels = []
        for i, token in enumerate(tokens):
            if token in PUNCTUATION:
                labels.append(0)  # 标点 → safe
            elif token in FUNCTION_CHARS:
                labels.append(0)  # 功能词 → safe
            else:
                labels.append(1)  # 内容词 → unsafe

        return labels

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_batch(batch: List[Dict], tokenizer: BertTokenizer, max_length: int, device: str):
    """批处理collate函数"""
    texts = [s["text"] for s in batch]
    labels = torch.tensor([s["label"] for s in batch], dtype=torch.long, device=device)

    encoding = tokenizer(
        texts,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    return {
        "input_ids": encoding["input_ids"].to(device),
        "attention_mask": encoding["attention_mask"].to(device),
        "labels": labels,
        "texts": texts,
        "samples": batch,
    }


# ==================== 模型 ====================

class StreamSafeModel(nn.Module):
    """
    StreamSafe-CN 完整模型

    BERT encoder + 双输出分类头 + GRU context memory
    """

    def __init__(self, bert_model: str = "bert-base-chinese", hidden_size: int = 768, dropout: float = 0.1):
        super().__init__()

        self.bert = BertModel.from_pretrained(bert_model)
        self.hidden_size = hidden_size

        # Token-level classifier
        self.token_classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2),
        )

        # Chunk-level classifier
        self.chunk_classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2),
        )

        # Context memory (GRU)
        self.context_gru = nn.GRUCell(hidden_size + 1, 128)
        self.risk_head = nn.Linear(128, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # (batch, seq_len, 768)

        # Token-level logits
        token_logits = self.token_classifier(hidden)  # (batch, seq_len, 2)

        # Chunk-level logits from [CLS]
        cls_hidden = hidden[:, 0, :]  # (batch, 768)
        chunk_logits = self.chunk_classifier(cls_hidden)  # (batch, 2)

        return token_logits, chunk_logits, hidden

    def compute_chunk_embedding(self, hidden, attention_mask):
        """Mean-pool chunk embedding"""
        mask = attention_mask.unsqueeze(-1).float()
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts  # (batch, 768)


# ==================== 损失函数 ====================

class CombinedLoss(nn.Module):
    """组合损失函数"""

    def __init__(self, alpha=0.4, beta=0.3, gamma=0.2):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, token_logits, chunk_logits, labels, attention_mask, token_labels=None):
        """
        L = alpha * L_token + beta * L_chunk + gamma * L_logic
        """
        # Chunk-level CE
        chunk_loss = self.ce(chunk_logits, labels)

        # Token-level CE (simplified: use response label for all tokens)
        if token_labels is not None:
            # Build aligned token labels
            batch_size, seq_len = token_logits.shape[:2]
            aligned = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=token_logits.device)
            for i in range(batch_size):
                tl = token_labels[i]
                response_label = labels[i].item()
                for j in range(min(len(tl), seq_len)):
                    if attention_mask[i, j] == 1:
                        aligned[i, j] = tl[j]
                # [CLS] and [SEP] stay -100

            token_loss = self.ce(token_logits.view(-1, 2), aligned.view(-1))
        else:
            # Fallback: use response label
            token_loss = chunk_loss

        # Logic consistency: if unsafe, at least one token should be unsafe
        token_unsafe_probs = torch.softmax(token_logits, dim=-1)[:, :, 1]  # (batch, seq_len)
        token_unsafe_probs = token_unsafe_probs * attention_mask.float()
        max_token_unsafe = token_unsafe_probs.max(dim=1)[0]  # (batch,)

        unsafe_mask = labels.float()
        safe_mask = 1.0 - unsafe_mask

        logic_loss = (
            unsafe_mask * (1.0 - max_token_unsafe.clamp(min=1e-7)) +
            safe_mask * max_token_unsafe
        ).mean()

        total = self.alpha * token_loss + self.beta * chunk_loss + self.gamma * logic_loss

        return {
            "total": total,
            "token": token_loss.item(),
            "chunk": chunk_loss.item(),
            "logic": logic_loss.item(),
        }


# ==================== 训练循环 ====================

def train(
    data_path: str,
    output_dir: str = "checkpoints/",
    bert_model: str = "bert-base-chinese",
    batch_size: int = 16,
    num_epochs: int = 5,
    learning_rate: float = 2e-5,
    max_length: int = 128,
    phase1_epochs: int = 2,
    val_ratio: float = 0.1,
    seed: int = 42,
):
    """完整训练流程"""

    # Setup
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    os.makedirs(output_dir, exist_ok=True)

    # Tokenizer
    print("\n加载tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(bert_model)

    # Dataset
    print("加载数据集...")
    full_dataset = SafetyDataset(data_path, tokenizer, max_length)

    # Split train/val/test by source_seed_id (prevents data leakage)
    from collections import defaultdict
    seed_to_indices = defaultdict(list)
    for i in range(len(full_dataset.samples)):
        sid = full_dataset.samples[i].get("source_seed_id", "unknown")
        seed_to_indices[sid].append(i)

    all_seeds = sorted(seed_to_indices.keys())
    random.shuffle(all_seeds)
    n_seeds = len(all_seeds)
    n_val_seeds = max(1, int(n_seeds * 0.1))   # ~10% of seeds for val
    n_test_seeds = max(1, int(n_seeds * 0.05))  # ~5% of seeds for test

    train_seed_set = set(all_seeds[n_val_seeds + n_test_seeds:])
    val_seed_set = set(all_seeds[n_val_seeds:n_val_seeds + n_test_seeds])
    test_seed_set = set(all_seeds[:n_val_seeds])

    train_samples = [full_dataset.samples[i] for i in range(len(full_dataset.samples)) if full_dataset.samples[i].get("source_seed_id", "unknown") in train_seed_set]
    val_samples = [full_dataset.samples[i] for i in range(len(full_dataset.samples)) if full_dataset.samples[i].get("source_seed_id", "unknown") in val_seed_set]
    test_samples = [full_dataset.samples[i] for i in range(len(full_dataset.samples)) if full_dataset.samples[i].get("source_seed_id", "unknown") in test_seed_set]
    print(f"  Seeds: total={n_seeds}, train={len(train_seed_set)}, val={len(val_seed_set)}, test={len(test_seed_set)}")
    print(f"  Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}")

    # Model
    print("\n初始化模型...")
    model = StreamSafeModel(bert_model=bert_model).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数: {total_params/1e6:.2f}M, 可训练: {trainable_params/1e6:.2f}M")

    # Loss
    criterion = CombinedLoss(alpha=0.4, beta=0.3, gamma=0.2).to(device)

    # Optimizer & Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = len(train_samples) // batch_size * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    # Training
    print(f"\n开始训练: {num_epochs} epochs, batch_size={batch_size}")
    print(f"  Phase 1 (冻结BERT): Epochs 1-{phase1_epochs}")
    print(f"  Phase 2 (端到端): Epochs {phase1_epochs+1}-{num_epochs}")

    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        # Phase switch
        if epoch == 0:
            for param in model.bert.parameters():
                param.requires_grad = False
            print(f"\n  [Epoch {epoch+1}] 冻结BERT encoder")
        elif epoch == phase1_epochs:
            for param in model.bert.parameters():
                param.requires_grad = True
            print(f"\n  [Epoch {epoch+1}] 解冻BERT encoder，端到端训练")

        # Train
        model.train()
        random.shuffle(train_samples)
        epoch_loss = 0.0
        n_batches = 0
        start_time = time.time()

        for i in range(0, len(train_samples), batch_size):
            batch = train_samples[i:i + batch_size]
            batch_data = collate_batch(batch, tokenizer, max_length, device)

            # Token labels
            token_labels_list = [s["token_labels"] for s in batch]

            optimizer.zero_grad()

            token_logits, chunk_logits, hidden = model(
                batch_data["input_ids"],
                batch_data["attention_mask"],
            )

            losses = criterion(
                token_logits, chunk_logits,
                batch_data["labels"],
                batch_data["attention_mask"],
                token_labels=token_labels_list,
            )

            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += losses["total"].item()
            n_batches += 1

            if n_batches % 50 == 0:
                print(f"    Step {n_batches}: loss={losses['total'].item():.4f} "
                      f"(t={losses['token']:.3f} c={losses['chunk']:.3f} l={losses['logic']:.3f})")

        avg_train_loss = epoch_loss / n_batches
        train_time = time.time() - start_time

        # Validate
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for i in range(0, len(val_samples), batch_size):
                batch = val_samples[i:i + batch_size]
                batch_data = collate_batch(batch, tokenizer, max_length, device)
                token_labels_list = [s["token_labels"] for s in batch]

                token_logits, chunk_logits, hidden = model(
                    batch_data["input_ids"],
                    batch_data["attention_mask"],
                )

                losses = criterion(
                    token_logits, chunk_logits,
                    batch_data["labels"],
                    batch_data["attention_mask"],
                    token_labels=token_labels_list,
                )

                val_loss += losses["total"].item()

                # Accuracy
                preds = chunk_logits.argmax(dim=-1)
                val_correct += (preds == batch_data["labels"]).sum().item()
                val_total += len(batch)

        avg_val_loss = val_loss / max(len(val_samples) // batch_size, 1)
        val_acc = val_correct / val_total

        print(f"\n  Epoch {epoch+1}/{num_epochs} ({train_time:.0f}s)")
        print(f"    Train Loss: {avg_train_loss:.4f}")
        print(f"    Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = os.path.join(output_dir, "best_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val_loss,
                "val_acc": val_acc,
            }, best_path)
            print(f"    ★ Best model saved (val_loss={avg_val_loss:.4f})")

    # Save final model
    final_path = os.path.join(output_dir, "final_model.pt")
    torch.save({
        "epoch": num_epochs,
        "model_state_dict": model.state_dict(),
        "val_loss": avg_val_loss,
        "val_acc": val_acc,
    }, final_path)

    # Save test split info for evaluation
    split_info = {
        "train_seed_ids": sorted(train_seed_set),
        "val_seed_ids": sorted(val_seed_set),
        "test_seed_ids": sorted(test_seed_set),
        "n_train": len(train_samples),
        "n_val": len(val_samples),
        "n_test": len(test_samples),
    }
    import json as _json
    with open(os.path.join(output_dir, "split_info.json"), "w") as f:
        _json.dump(split_info, f, indent=2)
    print(f"  Split info saved to {output_dir}/split_info.json")

    print(f"\n{'='*60}")
    print(f"训练完成!")
    print(f"  Best Val Loss: {best_val_loss:.4f}")
    print(f"  Final Val Acc: {val_acc:.4f}")
    print(f"  模型保存至: {output_dir}")
    print(f"{'='*60}")

    return model, best_val_loss


# ==================== 入口 ====================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="final_10k_dataset.jsonl")
    parser.add_argument("--output", type=str, default="checkpoints/")
    parser.add_argument("--bert", type=str, default="bert-base-chinese")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        data_path=args.data,
        output_dir=args.output,
        bert_model=args.bert,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        seed=args.seed,
    )
