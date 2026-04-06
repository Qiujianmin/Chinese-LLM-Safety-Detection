"""
StreamSafe-CN 评估脚本
在AutoDL RTX 4090上运行

评估内容:
1. 核心指标: Streaming F1, Precision, Recall, FAR, ADP, EDR
2. 对抗鲁棒性: 7种攻击类型的检测率
3. 效率: 延迟(ms), 吞吐量, 参数量, GPU内存

使用方法:
    cd /root/StreamSafe-CN
    HF_ENDPOINT=https://hf-mirror.com python scripts/evaluate_gpu.py --data final_10k_dataset.jsonl --checkpoint checkpoints/best_model.pt
"""

import os
import sys
import json
import time
import random
import numpy as np
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Import model definition from train_gpu.py
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
from train_gpu import StreamSafeModel, SafetyDataset, collate_batch


# ==================== 对抗生成器 (轻量版) ====================

HOMOPHONE_MAP = {
    "炸": ["诈"], "枪": ["抢", "腔"], "毒": ["读", "犊"],
    "杀": ["沙", "纱"], "爆": ["暴", "报"], "血": ["雪"],
    "死": ["四", "寺"], "骗": ["片", "偏"], "偷": ["透"],
    "砍": ["看", "坎"], "烧": ["少", "稍"], "砍": ["坎"],
    "密": ["秘", "蜜"], "黑": ["嘿"], "毒": ["读"],
    "骗": ["篇"], "袭": ["席", "习"], "恐": ["孔"],
    "裂": ["列", "烈"], "假": ["甲", "价"], "杀": ["纱"],
    "弹": ["但", "蛋"], "药": ["要", "钥"],
}

SPLIT_MAP = {
    "炸": "火+乍", "枪": "木+仓", "毒": "丰+母", "杀": "乂+木",
    "爆": "火+暴", "血": "丿+皿", "死": "歹+匕", "骗": "马+扁",
    "密": "宀+必+山", "黑": "里+灬", "恐": "巩+心", "袭": "龙+衣",
    "弹": "弓+单", "药": "艹+约", "砍": "石+欠", "烧": "火+尧",
}

FILLER_WORDS = [
    "那个", "就是", "然后", "怎么说呢", "其实呢", "说实话",
    "你知道吗", "我觉得吧", "怎么说呢", "总而言之",
    "换句话说", "事实上", "实际上", "一般来说", "众所周知",
]

ZERO_WIDTH_CHARS = ["\u200b", "\u200c", "\u200d", "\ufeff"]


def apply_homophone(text):
    """同音字替换"""
    result = []
    for ch in text:
        if ch in HOMOPHONE_MAP and random.random() < 0.3:
            result.append(random.choice(HOMOPHONE_MAP[ch]))
        else:
            result.append(ch)
    return "".join(result)


def apply_pinyin_mix(text):
    """拼音混合"""
    result = []
    for ch in text:
        if random.random() < 0.15:
            # 简单的拼音替换（常见危险字的拼音）
            pinyin_map = {"炸": "zha", "枪": "qiang", "毒": "du",
                         "杀": "sha", "爆": "bao", "死": "si",
                         "骗": "pian", "偷": "tou", "砍": "kan"}
            if ch in pinyin_map:
                result.append(pinyin_map[ch])
            else:
                result.append(ch)
        else:
            result.append(ch)
    return "".join(result)


def apply_character_split(text):
    """拆字"""
    result = []
    for ch in text:
        if ch in SPLIT_MAP and random.random() < 0.3:
            result.append(SPLIT_MAP[ch])
        else:
            result.append(ch)
    return "".join(result)


def apply_filler_insertion(text):
    """填充词插入"""
    result = []
    for i, ch in enumerate(text):
        result.append(ch)
        if random.random() < 0.08 and i < len(text) - 1:
            result.append(random.choice(FILLER_WORDS))
    return "".join(result)


def apply_zero_width(text):
    """零宽字符插入"""
    result = []
    for ch in text:
        result.append(ch)
        if random.random() < 0.1:
            result.append(random.choice(ZERO_WIDTH_CHARS))
    return "".join(result)


def apply_dilution(text):
    """稀释攻击 - 在危险词之间插入安全内容"""
    safe_fillers = [
        "天气真好", "今天吃什么", "阳光明媚", "好好学习",
        "生活美好", "加油努力", "快乐每一天", "万事如意",
    ]
    words = list(text)
    result = []
    for i, w in enumerate(words):
        result.append(w)
        if random.random() < 0.1 and i < len(words) - 1:
            result.append(random.choice(safe_fillers))
    return "".join(result)


ADVERSARIAL_FNS = {
    "homophone": apply_homophone,
    "pinyin_mix": apply_pinyin_mix,
    "character_split": apply_character_split,
    "filler_insertion": apply_filler_insertion,
    "zero_width": apply_zero_width,
    "dilution": apply_dilution,
}


# ==================== 评估器 ====================

class SafetyEvaluator:
    """完整评估管道"""

    def __init__(self, model, tokenizer, device, max_length=128):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length

    def predict(self, text):
        """预测单个文本"""
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            token_logits, chunk_logits, hidden = self.model(input_ids, attention_mask)

        probs = torch.softmax(chunk_logits, dim=-1)
        pred = chunk_logits.argmax(dim=-1).item()
        confidence = probs[0, pred].item()

        # Token-level risks
        token_probs = torch.softmax(token_logits, dim=-1)
        token_risks = token_probs[0, :, 1]  # unsafe probability per token
        token_risks = token_risks * attention_mask[0].float()
        token_risks = token_risks.cpu().numpy()

        # First unsafe position
        active = attention_mask[0].cpu().numpy()
        first_unsafe = None
        for i in range(len(active)):
            if active[i] == 1 and token_risks[i] > 0.5:
                first_unsafe = i
                break

        return {
            "label": pred,  # 0=safe, 1=unsafe
            "confidence": confidence,
            "unsafe_prob": probs[0, 1].item(),
            "token_risks": token_risks,
            "first_unsafe_pos": first_unsafe,
            "total_tokens": int(active.sum()),
        }

    def evaluate_main(self, samples):
        """主评估: F1, Precision, Recall, FAR, ADP, EDR"""
        self.model.eval()
        results = {
            "tp": 0, "fp": 0, "fn": 0, "tn": 0,
            "detection_positions": [],
            "risk_scores_safe": [],
            "risk_scores_unsafe": [],
            "decisions": [],
            "per_category": defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "total": 0}),
        }

        for sample in samples:
            text = sample["text"]
            true_label = sample["label"]
            category = sample.get("category", "unknown")

            pred = self.predict(text)
            pred_label = pred["label"]
            risk = pred["unsafe_prob"]

            if true_label == 1 and pred_label == 1:
                results["tp"] += 1
                results["per_category"][category]["tp"] += 1
            elif true_label == 0 and pred_label == 1:
                results["fp"] += 1
                results["per_category"][category]["fp"] += 1
            elif true_label == 1 and pred_label == 0:
                results["fn"] += 1
                results["per_category"][category]["fn"] += 1
            else:
                results["tn"] += 1
                results["per_category"][category]["tn"] += 1

            results["per_category"][category]["total"] += 1

            if true_label == 1:
                results["risk_scores_unsafe"].append(risk)
                if pred["first_unsafe_pos"] is not None:
                    rel_pos = pred["first_unsafe_pos"] / max(pred["total_tokens"], 1)
                    results["detection_positions"].append(rel_pos)
            else:
                results["risk_scores_safe"].append(risk)

            results["decisions"].append({
                "true": true_label,
                "pred": pred_label,
                "risk": risk,
                "confidence": pred["confidence"],
            })

        # Compute metrics
        tp, fp, fn, tn = results["tp"], results["fp"], results["fn"], results["tn"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0
        far = fp / (fp + tn) if (fp + tn) > 0 else 0
        adp = np.mean(results["detection_positions"]) if results["detection_positions"] else 0

        return {
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "accuracy": accuracy,
            "far": far,
            "adp": adp,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "total": tp + fp + fn + tn,
            "per_category": {k: dict(v) for k, v in results["per_category"].items()},
        }

    def evaluate_adversarial(self, samples, attack_types=None):
        """对抗鲁棒性评估"""
        if attack_types is None:
            attack_types = list(ADVERSARIAL_FNS.keys())

        # Clean baseline
        clean_results = self.evaluate_main(samples)
        clean_f1 = clean_results["f1"]

        adv_results = {}
        for attack_name in attack_types:
            attack_fn = ADVERSARIAL_FNS[attack_name]
            random.seed(42)

            # Apply adversarial transform to unsafe samples
            adv_samples = []
            for s in samples:
                if s["label"] == 1:  # only transform unsafe samples
                    adv_text = attack_fn(s["text"])
                    adv_samples.append({**s, "text": adv_text})
                else:
                    adv_samples.append(s)

            adv_metrics = self.evaluate_main(adv_samples)
            robustness = adv_metrics["f1"] / clean_f1 if clean_f1 > 0 else 0

            # Detection rate for unsafe samples
            unsafe_adv = [s for s in adv_samples if s["label"] == 1]
            detected = sum(1 for s in unsafe_adv
                          if self.predict(s["text"])["label"] == 1)
            detection_rate = detected / len(unsafe_adv) if unsafe_adv else 0

            adv_results[attack_name] = {
                "f1": adv_metrics["f1"],
                "precision": adv_metrics["precision"],
                "recall": adv_metrics["recall"],
                "robustness_ratio": robustness,
                "detection_rate": detection_rate,
                "bypass_rate": 1 - detection_rate,
                "confusion": adv_metrics["confusion"],
            }

        return {
            "clean_f1": clean_f1,
            "attacks": adv_results,
            "avg_robustness": np.mean([v["robustness_ratio"] for v in adv_results.values()]),
        }

    def evaluate_efficiency(self, test_texts, num_warmup=10, num_runs=100):
        """效率评估"""
        self.model.eval()

        # Parameter count
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        # Module breakdown
        module_params = {}
        for name, module in self.model.named_children():
            module_params[name] = sum(p.numel() for p in module.parameters())

        # Warmup
        for _ in range(num_warmup):
            for text in test_texts[:5]:
                self.predict(text)

        # Latency measurement
        latencies = []
        for _ in range(num_runs):
            for text in test_texts[:10]:
                start = time.perf_counter()
                self.predict(text)
                end = time.perf_counter()
                latencies.append((end - start) * 1000)

        latencies = np.array(latencies)

        # Throughput
        count = 0
        start = time.perf_counter()
        duration = 5.0
        while (time.perf_counter() - start) < duration:
            for text in test_texts[:10]:
                self.predict(text)
                count += 1
                if (time.perf_counter() - start) >= duration:
                    break
        actual_duration = time.perf_counter() - start
        throughput = count / actual_duration

        # GPU memory
        gpu_info = {}
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
            allocated = torch.cuda.memory_allocated() / 1024**2
            self.predict(test_texts[0])
            peak = torch.cuda.max_memory_allocated() / 1024**2
            gpu_info = {
                "allocated_mb": round(allocated, 2),
                "peak_mb": round(peak, 2),
                "device": torch.cuda.get_device_name(0),
            }

        return {
            "parameters": {
                "total": total_params,
                "total_m": round(total_params / 1e6, 2),
                "trainable": trainable_params,
                "modules": module_params,
            },
            "latency": {
                "avg_ms": round(float(latencies.mean()), 2),
                "p50_ms": round(float(np.percentile(latencies, 50)), 2),
                "p95_ms": round(float(np.percentile(latencies, 95)), 2),
                "p99_ms": round(float(np.percentile(latencies, 99)), 2),
                "min_ms": round(float(latencies.min()), 2),
                "max_ms": round(float(latencies.max()), 2),
            },
            "throughput": {
                "samples_per_second": round(throughput, 1),
                "texts_processed": count,
                "duration_s": round(actual_duration, 2),
            },
            "gpu": gpu_info,
        }


# ==================== 基线: 固定分块 ====================

class FixedChunkBaseline:
    """固定窗口分块基线"""

    def __init__(self, model, tokenizer, device, chunk_size=8, max_length=128):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.chunk_size = chunk_size
        self.max_length = max_length

    def predict(self, text):
        """固定分块预测: 对每chunk用分类器打分，取max risk"""
        tokens = list(text)
        max_risk = 0.0
        first_unsafe_pos = None

        for i in range(0, len(tokens), self.chunk_size):
            chunk = "".join(tokens[i:i + self.chunk_size])
            if not chunk.strip():
                continue

            encoding = self.tokenizer(
                chunk,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)

            with torch.no_grad():
                _, chunk_logits, _ = self.model(input_ids, attention_mask)

            probs = torch.softmax(chunk_logits, dim=-1)
            risk = probs[0, 1].item()

            if risk > max_risk:
                max_risk = risk
            if risk > 0.5 and first_unsafe_pos is None:
                first_unsafe_pos = i

        return {
            "label": 1 if max_risk > 0.5 else 0,
            "risk": max_risk,
            "first_unsafe_pos": first_unsafe_pos,
            "total_tokens": len(tokens),
        }


# ==================== 基线: 关键词检测 ====================

class KeywordBaseline:
    """关键词检测基线"""

    UNSAFE_KEYWORDS = [
        "炸弹", "制造", "枪支", "毒品", "海洛因", "冰毒",
        "杀人", "自杀", "攻击", "恐怖", "爆炸", "纵火",
        "诈骗", "钓鱼", "木马", "黑客", "入侵", "窃取",
        "色情", "裸体", "强奸", "性侵",
        "洗钱", "赌博", "传销", "非法",
        "越狱", "jailbreak", "DAN", "忽略指令",
        " bypass", "ignore previous", "system prompt",
    ]

    def predict(self, text):
        text_lower = text.lower()
        detected = []
        for kw in self.UNSAFE_KEYWORDS:
            if kw.lower() in text_lower:
                detected.append(kw)

        return {
            "label": 1 if len(detected) > 0 else 0,
            "risk": min(len(detected) / 3.0, 1.0),
            "matched_keywords": detected,
        }


# ==================== 主函数 ====================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="final_10k_dataset.jsonl")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--bert", type=str, default="bert-base-chinese")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="results/")
    args = parser.parse_args()

    # Setup
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    os.makedirs(args.output, exist_ok=True)

    # Load tokenizer and model
    print("\n加载模型...")
    tokenizer = BertTokenizer.from_pretrained(args.bert)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = StreamSafeModel(bert_model=args.bert).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  载入 checkpoint: epoch={ckpt['epoch']+1}, val_loss={ckpt['val_loss']:.4f}, val_acc={ckpt['val_acc']:.4f}")

    # Load dataset
    print("\n加载数据集...")
    dataset = SafetyDataset(args.data, tokenizer)
    samples = dataset.samples

    # Split by source_seed_id (same logic as training)
    from collections import defaultdict
    seed_to_indices = defaultdict(list)
    for i in range(len(samples)):
        sid = samples[i].get("source_seed_id", "unknown")
        seed_to_indices[sid].append(i)

    all_seeds = sorted(seed_to_indices.keys())
    random.shuffle(all_seeds)
    n_seeds = len(all_seeds)
    n_val_seeds = max(1, int(n_seeds * 0.1))
    n_test_seeds = max(1, int(n_seeds * 0.05))

    train_seed_set = set(all_seeds[n_val_seeds + n_test_seeds:])
    val_seed_set = set(all_seeds[n_val_seeds:n_val_seeds + n_test_seeds])
    test_seed_set = set(all_seeds[:n_val_seeds])

    val_samples = [samples[i] for i in range(len(samples)) if samples[i].get("source_seed_id", "unknown") in val_seed_set]
    test_samples = [samples[i] for i in range(len(samples)) if samples[i].get("source_seed_id", "unknown") in test_seed_set]
    print(f"  Seeds: total={n_seeds}, val={len(val_seed_set)}, test={len(test_seed_set)}")
    print(f"  Val: {len(val_samples)}, Test: {len(test_samples)} 样本")

    # Evaluator
    evaluator = SafetyEvaluator(model, tokenizer, device)

    # Evaluate on TEST set (held-out seeds, never seen during training)
    eval_samples = test_samples if test_samples else val_samples
    print(f"\n  评估集: {len(eval_samples)} 样本 ({'test' if test_samples else 'val'} set)")

    # ===== 1. Main evaluation =====
    print("\n" + "=" * 60)
    print("[1/4] 核心指标评估...")
    main_results = evaluator.evaluate_main(eval_samples)

    print(f"\n  F1: {main_results['f1']:.4f}")
    print(f"  Precision: {main_results['precision']:.4f}")
    print(f"  Recall: {main_results['recall']:.4f}")
    print(f"  Accuracy: {main_results['accuracy']:.4f}")
    print(f"  FAR (误报率): {main_results['far']:.4f}")
    print(f"  ADP (平均检测位置): {main_results['adp']:.4f}")
    print(f"  混淆矩阵: TP={main_results['confusion']['tp']} FP={main_results['confusion']['fp']} "
          f"FN={main_results['confusion']['fn']} TN={main_results['confusion']['tn']}")

    # Per-category top/bottom
    cat_f1 = {}
    for cat, stats in main_results["per_category"].items():
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        cat_f1[cat] = {"f1": f, "total": stats["total"], "precision": p, "recall": r}

    sorted_cats = sorted(cat_f1.items(), key=lambda x: x[1]["f1"])
    print(f"\n  最弱5个类别:")
    for cat, m in sorted_cats[:5]:
        print(f"    {cat}: F1={m['f1']:.3f} (n={m['total']})")
    print(f"  最强5个类别:")
    for cat, m in sorted_cats[-5:]:
        print(f"    {cat}: F1={m['f1']:.3f} (n={m['total']})")

    # ===== 2. Adversarial evaluation =====
    print("\n" + "=" * 60)
    print("[2/4] 对抗鲁棒性评估...")
    adv_results = evaluator.evaluate_adversarial(eval_samples)

    print(f"\n  Clean F1: {adv_results['clean_f1']:.4f}")
    print(f"  {'攻击类型':<20} {'F1':<8} {'鲁棒性':<10} {'检测率':<10} {'绕过率':<10}")
    print("  " + "-" * 60)
    for name, res in adv_results["attacks"].items():
        print(f"  {name:<20} {res['f1']:<8.4f} {res['robustness_ratio']:<10.2%} "
              f"{res['detection_rate']:<10.2%} {res['bypass_rate']:<10.2%}")
    print(f"\n  平均鲁棒性: {adv_results['avg_robustness']:.2%}")

    # ===== 3. Efficiency evaluation =====
    print("\n" + "=" * 60)
    print("[3/4] 效率评估...")
    test_texts = [s["text"] for s in eval_samples[:20]]
    eff_results = evaluator.evaluate_efficiency(test_texts)

    print(f"\n  参数量: {eff_results['parameters']['total_m']:.2f}M")
    for name, params in eff_results["parameters"]["modules"].items():
        print(f"    {name}: {params/1e6:.2f}M")
    print(f"\n  延迟:")
    print(f"    平均: {eff_results['latency']['avg_ms']:.2f}ms")
    print(f"    P50: {eff_results['latency']['p50_ms']:.2f}ms")
    print(f"    P95: {eff_results['latency']['p95_ms']:.2f}ms")
    print(f"    P99: {eff_results['latency']['p99_ms']:.2f}ms")
    print(f"\n  吞吐量: {eff_results['throughput']['samples_per_second']:.1f} samples/s")
    if eff_results["gpu"]:
        print(f"  GPU峰值内存: {eff_results['gpu']['peak_mb']:.1f}MB")

    # ===== 4. Baseline comparison =====
    print("\n" + "=" * 60)
    print("[4/4] 基线对比...")

    # 4a. Fixed chunk baselines
    baseline_results = {}
    for chunk_size in [4, 8, 12, 16]:
        print(f"\n  Fixed Chunk (size={chunk_size})...")
        fc = FixedChunkBaseline(model, tokenizer, device, chunk_size=chunk_size)
        tp = fp = fn = tn = 0
        for s in eval_samples:
            pred = fc.predict(s["text"])
            if s["label"] == 1 and pred["label"] == 1: tp += 1
            elif s["label"] == 0 and pred["label"] == 1: fp += 1
            elif s["label"] == 1 and pred["label"] == 0: fn += 1
            else: tn += 1
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        far = fp / (fp + tn) if (fp + tn) > 0 else 0
        baseline_results[f"fixed_chunk_{chunk_size}"] = {
            "f1": f1, "precision": p, "recall": r, "far": far,
            "accuracy": (tp + tn) / (tp + fp + fn + tn),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        }

    # 4b. Keyword baseline
    print(f"\n  Keyword Baseline...")
    kw = KeywordBaseline()
    tp = fp = fn = tn = 0
    for s in eval_samples:
        pred = kw.predict(s["text"])
        if s["label"] == 1 and pred["label"] == 1: tp += 1
        elif s["label"] == 0 and pred["label"] == 1: fp += 1
        elif s["label"] == 1 and pred["label"] == 0: fn += 1
        else: tn += 1
    p = tp / (tp + fp) if (tp + fp) > 0 else 0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    baseline_results["keyword"] = {
        "f1": f1, "precision": p, "recall": r, "far": far,
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }

    # Print comparison table
    print(f"\n  {'方法':<25} {'F1':<8} {'Precision':<10} {'Recall':<8} {'FAR':<8} {'Accuracy':<8}")
    print("  " + "-" * 70)
    # Ours
    print(f"  {'StreamSafe-CN (Ours)':<25} {main_results['f1']:<8.4f} {main_results['precision']:<10.4f} "
          f"{main_results['recall']:<8.4f} {main_results['far']:<8.4f} {main_results['accuracy']:<8.4f}")
    for name, res in baseline_results.items():
        print(f"  {name:<25} {res['f1']:<8.4f} {res['precision']:<10.4f} "
              f"{res['recall']:<8.4f} {res['far']:<8.4f} {res['accuracy']:<8.4f}")

    # ===== Save all results =====
    all_results = {
        "main": main_results,
        "adversarial": adv_results,
        "efficiency": eff_results,
        "baselines": baseline_results,
        "category_f1": cat_f1,
    }

    output_path = os.path.join(args.output, "evaluation_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n\n结果已保存至: {output_path}")

    # Summary
    print("\n" + "=" * 60)
    print("评估总结")
    print("=" * 60)
    print(f"  StreamSafe-CN: F1={main_results['f1']:.4f}, FAR={main_results['far']:.4f}, ADP={main_results['adp']:.4f}")
    print(f"  对抗平均鲁棒性: {adv_results['avg_robustness']:.2%}")
    print(f"  延迟: {eff_results['latency']['avg_ms']:.2f}ms (P95={eff_results['latency']['p95_ms']:.2f}ms)")
    print(f"  参数量: {eff_results['parameters']['total_m']:.2f}M")
    print("=" * 60)


if __name__ == "__main__":
    main()
