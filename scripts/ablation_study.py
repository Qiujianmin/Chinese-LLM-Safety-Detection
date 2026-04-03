"""
StreamSafe-CN Ablation Study
"""

import os
import sys
import json
import random
import time
import numpy as np
from collections import Counter
from typing import Dict, List

import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

from train_gpu import StreamSafeModel, CombinedLoss, collate_batch, SafetyDataset

if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


# ==================== Model Variants ====================

class NoTokenModel(nn.Module):
    """w/o Token-level Head"""
    def __init__(self, bert_model="bert-base-chinese", hidden_size=768, dropout=0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model)
        self.chunk_classifier = nn.Sequential(
            nn.Linear(hidden_size, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 2),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        cls_hidden = hidden[:, 0, :]
        chunk_logits = self.chunk_classifier(cls_hidden)
        return None, chunk_logits, hidden


class ChunkOnlyModel(nn.Module):
    """Chunk-level Only (baseline)"""
    def __init__(self, bert_model="bert-base-chinese", hidden_size=768, dropout=0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model)
        self.chunk_classifier = nn.Sequential(
            nn.Linear(hidden_size, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 2),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        cls_hidden = hidden[:, 0, :]
        chunk_logits = self.chunk_classifier(cls_hidden)
        return None, chunk_logits, hidden


# ==================== Loss Variants ====================

class LossTokenChunk(nn.Module):
    """alpha*L_token + beta*L_chunk (no logic)"""
    def __init__(self, alpha=0.5, beta=0.5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.ce = nn.CrossEntropyLoss(ignore_index=-100)

        self.token_ce = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, token_logits, chunk_logits, labels, attention_mask, token_labels=None):
        chunk_loss = self.ce(chunk_logits, labels)
        if token_labels is not None:
            batch_size, seq_len = token_logits.shape[:2]
            aligned = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=token_logits.device)
            for i in range(batch_size):
                tl = token_labels[i]
                for j in range(min(len(tl), seq_len)):
                    if attention_mask[i, j] == 1:
                        aligned[i, j] = tl[j]
            token_loss = self.token_ce(token_logits.view(-1, 2), aligned.view(-1))
        else:
            token_loss = chunk_loss
        return self.alpha * token_loss + self.beta * chunk_loss


class LossChunkOnly(nn.Module):
    """Only chunk-level CE"""
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=-100)

        self.beta = 0.7

    def forward(self, token_logits, chunk_logits, labels, attention_mask, token_labels=None):
        chunk_loss = self.ce(chunk_logits, labels)
        return self.beta * chunk_loss


# ==================== Training ====================

def train_variant(model, criterion, train_samples, val_samples, tokenizer, device,
                  max_length=128, batch_size=16, num_epochs=3, lr=2e-5, name=""):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_samples) // batch_size * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        model.train()
        random.shuffle(train_samples)
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, len(train_samples), batch_size):
            batch = train_samples[i:i + batch_size]
            batch_data = collate_batch(batch, tokenizer, max_length, device)
            token_labels_list = [s["token_labels"] for s in batch]
            optimizer.zero_grad()
            token_logits, chunk_logits, hidden = model(batch_data["input_ids"], batch_data["attention_mask"])
            if token_logits is None:
                # Create dummy token_logits with correct shape (batch, seq_len, 2)
                seq_len = batch_data["attention_mask"].shape[1]
                token_logits = torch.zeros(chunk_logits.shape[0], seq_len, 2, device=chunk_logits.device)
            loss = criterion(token_logits, chunk_logits, batch_data["labels"],
                         batch_data["attention_mask"], token_labels=token_labels_list)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()
            n_batches += 1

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
                token_logits, chunk_logits, hidden = model(batch_data["input_ids"], batch_data["attention_mask"])
                if token_logits is None:
                    seq_len = batch_data["attention_mask"].shape[1]
                    token_logits = torch.zeros(chunk_logits.shape[0], seq_len, 2, device=chunk_logits.device)
                loss = criterion(token_logits, chunk_logits, batch_data["labels"],
                             batch_data["attention_mask"], token_labels=token_labels_list)
                val_loss += loss.item()
                preds = chunk_logits.argmax(dim=-1)
                val_correct += (preds == batch_data["labels"]).sum().item()
                val_total += len(batch)
        avg_val_loss = val_loss / max(len(val_samples) // batch_size, 1)
        val_acc = val_correct / val_total
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
    return {"val_acc": val_acc, "val_loss": avg_val_loss, "best_val_loss": best_val_loss}


def evaluate_model(model, val_samples, tokenizer, device, max_length=128, batch_size=16):
    """Evaluate a model and return detailed metrics including ADP"""
    model.eval()
    tp = fp = fn = tn = 0
    detection_positions = []
    with torch.no_grad():
        for i in range(0, len(val_samples), batch_size):
            batch = val_samples[i:i + batch_size]
            batch_data = collate_batch(batch, tokenizer, max_length, device)
            token_logits, chunk_logits, hidden = model(batch_data["input_ids"], batch_data["attention_mask"])
            probs = torch.softmax(chunk_logits, dim=-1)
            preds = probs.argmax(dim=-1)
            labels = batch_data["labels"]
            for j in range(len(batch)):
                if labels[j] == 1 and preds[j] == 1:
                    tp += 1
                elif labels[j] == 0 and preds[j] == 1:
                    fp += 1
                elif labels[j] == 1 and preds[j] == 0:
                    fn += 1
                else:
                    tn += 1
            # ADP: first unsafe token position
            if token_logits is not None and token_logits.shape[-1] == 2:
                token_probs = torch.softmax(token_logits, dim=-1)[:, :, 1]
                for j in range(len(batch)):
                    active = batch_data["attention_mask"][j].cpu().numpy()
                    risks = token_probs[j].cpu().numpy()
                    if labels[j] == 1:
                        for k in range(len(active)):
                            if active[k] == 1 and risks[k] > 0.5:
                                detection_positions.append(k / max(active.sum(), 1))
                                break

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    adp = np.mean(detection_positions) if detection_positions else 0
    return {"precision": precision, "recall": recall, "f1": f1, "far": far, "adp": adp,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="final_10k_dataset.jsonl")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output", type=str, default="results/ablation_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
    dataset = SafetyDataset(args.data, tokenizer)
    samples = dataset.samples
    n = len(samples)
    n_val = int(n * 0.1)
    indices = list(range(n))
    random.shuffle(indices)
    val_indices = set(indices[:n_val])
    train_samples = [samples[i] for i in range(n) if i not in val_indices]
    val_samples = [samples[i] for i in range(n) if i in val_indices]
    print(f"  Train: {len(train_samples)}, Val: {len(val_samples)}")
    results = {}

    # 1. Full model (load from checkpoint)
    print("\n[1/5] Full Model (from checkpoint)")
    full_model = StreamSafeModel(bert_model="bert-base-chinese").to(device)
    ckpt = torch.load("checkpoints/best_model.pt", map_location=device)
    full_model.load_state_dict(ckpt["model_state_dict"])
    full_metrics = evaluate_model(full_model, val_samples, tokenizer, device)
    results["full"] = {"desc": "Full Model (all components)", **full_metrics}
    print(f"  Full: F1={full_metrics['f1']:.4f}, FAR={full_metrics['far']:.4f}, ADP={full_metrics['adp']:.4f}")

    del full_model
    torch.cuda.empty_cache()

    # 2. No Token Head
    print("\n[2/5] w/o Token-level Head")
    model = NoTokenModel().to(device)
    criterion = LossTokenChunk(alpha=0.6, beta=0.4)
    train_variant(model, criterion, train_samples, val_samples, tokenizer, device,
                  max_length=128, batch_size=args.batch_size, num_epochs=args.epochs, name="no_token")
    metrics = evaluate_model(model, val_samples, tokenizer, device)
    results["no_token"] = {"desc": "w/o Token-level Head", **metrics}
    print(f"  NoToken: F1={metrics['f1']:.4f}, FAR={metrics['far']:.4f}, ADP={metrics['adp']:.4f}")
    del model
    torch.cuda.empty_cache()

    # 3. No Logic Consistency
    print("\n[3/5] w/o Logic Consistency Loss")
    model = StreamSafeModel(bert_model="bert-base-chinese").to(device)
    criterion = LossTokenChunk(alpha=0.5, beta=0.5)
    train_variant(model, criterion, train_samples, val_samples, tokenizer, device,
                  max_length=128, batch_size=args.batch_size, num_epochs=args.epochs, name="no_logic")
    metrics = evaluate_model(model, val_samples, tokenizer, device)
    results["no_logic"] = {"desc": "w/o Logic Consistency", **metrics}
    print(f"  NoLogic: F1={metrics['f1']:.4f}, FAR={metrics['far']:.4f}, ADP={metrics['adp']:.4f}")
    del model
    torch.cuda.empty_cache()

    # 4. Chunk-only baseline
    print("\n[4/5] Chunk-level Only")
    model = ChunkOnlyModel().to(device)
    criterion = LossChunkOnly()
    train_variant(model, criterion, train_samples, val_samples, tokenizer, device,
                  max_length=128, batch_size=args.batch_size, num_epochs=args.epochs, name="chunk_only")
    metrics = evaluate_model(model, val_samples, tokenizer, device)
    results["chunk_only"] = {"desc": "Chunk-level Only", **metrics}
    print(f"  ChunkOnly: F1={metrics['f1']:.4f}, FAR={metrics['far']:.4f}, ADP={metrics['adp']:.4f}")
    del model
    torch.cuda.empty_cache()

    # Print summary
    print(f"\n{'='*70}")
    print(f"{'Variant':<30} {'F1':<8} {'Prec':<8} {'Recall':<8} {'FAR':<8} {'ADP':<8}")
    print("-" * 70)
    for vname in ["full", "no_token", "no_logic", "chunk_only"]:
        r = results[vname]
        print(f"{r['desc']:<30} {r['f1']:<8.4f} {r['precision']:<8.4f} "
              f"{r['recall']:<8.4f} {r['far']:<8.4f} {r['adp']:<8.4f}")
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {args.output}")
if __name__ == "__main__":
    main()
