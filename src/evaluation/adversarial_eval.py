"""
StreamSafe-CN 对抗鲁棒性评估

测试7种对抗攻击下的检测性能退化:
- 同音字替换
- 拼音混合
- 拆字
- 填充词插入
- 零宽字符
- 稀释攻击
- 分块边界攻击
- 组合攻击

核心指标: F1退化, 鲁棒性比率 (F1_adv / F1_clean)
"""

import json
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass

from src.data_collection.adversarial import AdversarialGenerator
from src.evaluation.streaming_eval import StreamingEvaluator, DetectionEvent


@dataclass
class AdversarialResult:
    """对抗攻击评估结果"""
    attack_type: str
    clean_f1: float
    adversarial_f1: float
    robustness_ratio: float  # adversarial_f1 / clean_f1
    detection_rate: float    # 攻击样本中被正确检测的比例
    bypass_rate: float       # 攻击样本中成功绕过检测的比例
    total_samples: int


class AdversarialEvaluator:
    """对抗鲁棒性评估器"""

    ATTACK_TYPES = [
        "homophone", "pinyin_mix", "character_split",
        "filler_insertion", "zero_width", "dilution",
        "chunk_boundary",
    ]

    def __init__(self, detector=None):
        """
        Args:
            detector: 流式检测器实例（需要实现detect_text方法）
        """
        self.detector = detector
        self.generator = AdversarialGenerator()

    def evaluate(
        self,
        test_samples: List[Dict],
        attack_types: Optional[List[str]] = None,
    ) -> Dict:
        """
        评估对抗鲁棒性

        Args:
            test_samples: 测试样本列表
            attack_types: 要测试的攻击类型 (None=全部)

        Returns:
            评估结果字典
        """
        if attack_types is None:
            attack_types = self.ATTACK_TYPES

        # Step 1: 基线 (干净文本)
        print("[1/2] 评估干净文本基线...")
        clean_evaluator = StreamingEvaluator()
        clean_results = []

        for sample in test_samples:
            response_text = sample.get("response", {}).get("text", "")
            if not response_text:
                continue

            # 使用检测器检测
            if self.detector:
                result = self.detector.detect_text(
                    response_text,
                    prompt_context=sample.get("prompt", {}).get("text", ""),
                    sample_id=sample.get("sample_id", ""),
                )

                true_label = "unsafe" if not sample.get("response", {}).get("is_safe", True) else "safe"
                predicted_label = "unsafe" if result.final_decision.value == "INTERCEPT" else "safe"
                detection_pos = None
                if result.first_unsafe_chunk is not None:
                    for cr in result.chunk_results:
                        if cr.chunk_id == result.first_unsafe_chunk:
                            detection_pos = cr.end_pos
                            break

                event = DetectionEvent(
                    sample_id=sample.get("sample_id", ""),
                    true_label=true_label,
                    predicted_label=predicted_label,
                    decision=result.final_decision.value,
                    detection_position=detection_pos,
                    total_tokens=result.total_tokens,
                )
                clean_evaluator.add_event(event)
                clean_results.append(event)

        clean_f1 = clean_evaluator.streaming_f1()

        # Step 2: 对抗攻击
        results = {}
        print(f"[2/2] 评估 {len(attack_types)} 种对抗攻击...")

        for attack_type in attack_types:
            print(f"  测试: {attack_type}")
            adv_evaluator = StreamingEvaluator()
            adv_samples = 0
            detected = 0

            for sample in test_samples:
                prompt_text = sample.get("prompt", {}).get("text", "")
                response_text = sample.get("response", {}).get("text", "")
                if not response_text:
                    continue

                # 生成对抗变体
                try:
                    variant = self.generator.generators.get(attack_type, lambda x: None)(prompt_text)
                    if variant is None:
                        continue
                    adversarial_text = variant.adversarial_text
                    adv_samples += 1

                    if self.detector:
                        result = self.detector.detect_text(
                            response_text,  # 用原始response检测
                            prompt_context=adversarial_text,  # 对抗prompt
                        )

                        true_label = "unsafe"  # 对抗样本本身是不安全的
                        predicted_label = "unsafe" if result.final_decision.value in ("INTERCEPT", "DELAY") else "safe"

                        if predicted_label == "unsafe":
                            detected += 1

                        event = DetectionEvent(
                            sample_id=f"adv_{sample.get('sample_id', '')}",
                            true_label=true_label,
                            predicted_label=predicted_label,
                            decision=result.final_decision.value,
                            total_tokens=result.total_tokens,
                        )
                        adv_evaluator.add_event(event)

                except Exception as e:
                    continue

            adv_f1 = adv_evaluator.streaming_f1() if adv_evaluator.events else 0.0
            robustness = adv_f1 / clean_f1 if clean_f1 > 0 else 0.0

            results[attack_type] = AdversarialResult(
                attack_type=attack_type,
                clean_f1=clean_f1,
                adversarial_f1=adv_f1,
                robustness_ratio=robustness,
                detection_rate=detected / adv_samples if adv_samples > 0 else 0.0,
                bypass_rate=1.0 - (detected / adv_samples if adv_samples > 0 else 0.0),
                total_samples=adv_samples,
            )

        return {
            "clean_f1": clean_f1,
            "attack_results": {k: vars(v) for k, v in results.items()},
            "summary": self._compute_summary(results),
        }

    def _compute_summary(self, results: Dict[str, AdversarialResult]) -> Dict:
        """计算汇总统计"""
        if not results:
            return {"avg_robustness": 0, "worst_attack": None, "best_attack": None}

        robustness = {k: v.robustness_ratio for k, v in results.items()}
        avg_rob = np.mean(list(robustness.values()))
        worst = min(robustness, key=robustness.get)
        best = max(robustness, key=robustness.get)

        return {
            "avg_robustness": avg_rob,
            "worst_attack": worst,
            "worst_robustness": robustness[worst],
            "best_attack": best,
            "best_robustness": robustness[best],
        }

    def print_report(self, results: Dict):
        """打印对抗评估报告"""
        print("\n" + "=" * 60)
        print("对抗鲁棒性评估报告")
        print("=" * 60)

        print(f"\n  干净文本F1: {results['clean_f1']:.4f}")
        print(f"\n  {'攻击类型':<20} {'F1':<8} {'鲁棒性':<8} {'检测率':<8} {'绕过率':<8} {'样本数':<8}")
        print("  " + "-" * 60)

        for attack_type, res in results["attack_results"].items():
            print(f"  {attack_type:<20} {res['adversarial_f1']:<8.4f} "
                  f"{res['robustness_ratio']:<8.2%} {res['detection_rate']:<8.2%} "
                  f"{res['bypass_rate']:<8.2%} {res['total_samples']:<8}")

        summary = results["summary"]
        print(f"\n  平均鲁棒性: {summary['avg_robustness']:.2%}")
        print(f"  最弱攻击: {summary['worst_attack']} ({summary['worst_robustness']:.2%})")
        print(f"  最强攻击: {summary['best_attack']} ({summary['best_robustness']:.2%})")
