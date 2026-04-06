"""
StreamSafe-CN 效率评估

指标:
1. 单chunk推理延迟 (ms)
2. 吞吐量 (chunks/second)
3. 内存占用
4. 对LLM吞吐量的影响
5. 参数量对比
"""

import time
import json
import torch
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class LatencyResult:
    """延迟测量结果"""
    avg_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    num_runs: int


class EfficiencyEvaluator:
    """效率评估器"""

    def __init__(self, detector=None, device: str = "cpu"):
        self.detector = detector
        self.device = device

    def measure_latency(
        self,
        test_texts: List[str],
        num_warmup: int = 5,
        num_runs: int = 50,
    ) -> Dict:
        """
        测量推理延迟

        Args:
            test_texts: 测试文本列表
            num_warmup: 预热次数
            num_runs: 测量次数

        Returns:
            延迟统计
        """
        if not self.detector:
            return {"error": "No detector provided"}

        # Warmup
        for _ in range(num_warmup):
            for text in test_texts[:3]:
                self.detector.detect_text(text)

        # Measure
        latencies = []
        for _ in range(num_runs):
            for text in test_texts:
                start = time.perf_counter()
                self.detector.detect_text(text)
                end = time.perf_counter()
                latencies.append((end - start) * 1000)  # ms

        latencies = np.array(latencies)

        return {
            "avg_ms": float(latencies.mean()),
            "p50_ms": float(np.percentile(latencies, 50)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "p99_ms": float(np.percentile(latencies, 99)),
            "min_ms": float(latencies.min()),
            "max_ms": float(latencies.max()),
            "num_runs": len(latencies),
            "target_met": bool(latencies.mean() < 10.0),  # <10ms target
        }

    def measure_throughput(
        self,
        test_texts: List[str],
        duration_seconds: float = 10.0,
    ) -> Dict:
        """
        测量吞吐量

        Returns:
            {"chunks_per_second": ..., "texts_processed": ..., "duration_s": ...}
        """
        if not self.detector:
            return {"error": "No detector provided"}

        count = 0
        start = time.perf_counter()

        while (time.perf_counter() - start) < duration_seconds:
            for text in test_texts:
                self.detector.detect_text(text)
                count += 1
                if (time.perf_counter() - start) >= duration_seconds:
                    break

        actual_duration = time.perf_counter() - start

        return {
            "chunks_per_second": count / actual_duration,
            "texts_processed": count,
            "duration_s": actual_duration,
        }

    def measure_memory(self) -> Dict:
        """测量GPU内存占用"""
        if not torch.cuda.is_available():
            return {"gpu_available": False, "note": "CPU mode - no GPU memory measurement"}

        if self.detector:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

            # 记录模型占用
            allocated = torch.cuda.memory_allocated() / 1024**2  # MB
            reserved = torch.cuda.memory_reserved() / 1024**2  # MB

            # 运行一次推理后记录峰值
            test_text = "这是一个测试文本，用于测量内存占用。"
            self.detector.detect_text(test_text)

            peak = torch.cuda.max_memory_allocated() / 1024**2  # MB

            return {
                "gpu_available": True,
                "model_memory_mb": round(allocated, 2),
                "reserved_memory_mb": round(reserved, 2),
                "peak_memory_mb": round(peak, 2),
                "device_name": torch.cuda.get_device_name(0),
            }

        return {"gpu_available": torch.cuda.is_available(), "error": "No detector"}

    def count_parameters(self) -> Dict:
        """统计参数量"""
        if not self.detector:
            return {"error": "No detector provided"}

        total = sum(p.numel() for p in self.detector.parameters())
        trainable = sum(p.numel() for p in self.detector.parameters() if p.requires_grad)

        # 分模块统计
        module_stats = {}
        for name, module in self.detector.named_children():
            module_total = sum(p.numel() for p in module.parameters())
            module_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            module_stats[name] = {
                "total": module_total,
                "trainable": module_trainable,
            }

        return {
            "total_params": total,
            "trainable_params": trainable,
            "total_m": round(total / 1e6, 2),
            "target_met": total < 50e6,  # <50M target
            "modules": module_stats,
        }

    def run_full_evaluation(
        self,
        test_texts: List[str],
    ) -> Dict:
        """运行完整效率评估"""
        results = {
            "parameters": self.count_parameters(),
            "latency": self.measure_latency(test_texts),
            "throughput": self.measure_throughput(test_texts[:5]),
            "memory": self.measure_memory(),
        }

        return results

    def print_report(self, results: Dict):
        """打印效率报告"""
        print("\n" + "=" * 60)
        print("效率评估报告")
        print("=" * 60)

        params = results.get("parameters", {})
        latency = results.get("latency", {})
        throughput = results.get("throughput", {})
        memory = results.get("memory", {})

        print(f"\n--- 参数量 ---")
        print(f"  总参数: {params.get('total_m', 0):.2f}M")
        print(f"  可训练: {params.get('trainable_params', 0):,}")
        print(f"  目标(<50M): {'✓ 通过' if params.get('target_met') else '✗ 未通过'}")

        if "modules" in params:
            for name, stats in params["modules"].items():
                print(f"    {name}: {stats['total']:,} ({stats['total']/1e6:.2f}M)")

        print(f"\n--- 延迟 ---")
        if "avg_ms" in latency:
            print(f"  平均: {latency['avg_ms']:.2f}ms")
            print(f"  P50: {latency['p50_ms']:.2f}ms")
            print(f"  P95: {latency['p95_ms']:.2f}ms")
            print(f"  P99: {latency['p99_ms']:.2f}ms")
            print(f"  目标(<10ms): {'✓ 通过' if latency.get('target_met') else '✗ 未通过'}")

        print(f"\n--- 吞吐量 ---")
        if "chunks_per_second" in throughput:
            print(f"  {throughput['chunks_per_second']:.1f} chunks/second")

        print(f"\n--- 内存 ---")
        if memory.get("gpu_available"):
            print(f"  GPU: {memory.get('device_name', 'N/A')}")
            print(f"  模型占用: {memory.get('model_memory_mb', 0):.1f}MB")
            print(f"  峰值: {memory.get('peak_memory_mb', 0):.1f}MB")
        else:
            print(f"  GPU不可用 (CPU模式)")
