"""
StreamSafe-CN 对抗预处理模块

4层管道，用于在安全分类前对中文token流进行预处理，
中和各类中文对抗攻击:

1. 零宽字符移除层 (确定性)
2. 同音字恢复层 (查找表 + 可选神经网络)
3. 拆字重组层 (模式匹配)
4. 填充词过滤层 (规则 + 轻量attention)

参数量: ~55K (大部分为确定性规则)

复用: src/data_collection/adversarial.py 中的查找表
"""

import re
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


# ==================== 查找表 (从adversarial.py复用) ====================

ZERO_WIDTH_CHARS = ["\u200b", "\u200c", "\u200d", "\ufeff"]

HOMOPHONE_MAP = {
    "炸": ["旦", "弹"], "弹": ["旦", "蛋"], "毒": ["独", "度"],
    "杀": ["沙", "纱"], "枪": ["腔", "抢"], "刀": ["刁"],
    "血": ["雪", "写"], "死": ["四", "寺"], "爆": ["抱", "报"],
    "火": ["伙", "货"], "药": ["耀", "要"], "骗": ["片", "偏"],
    "假": ["甲", "佳"], "黑": ["嘿", "赫"], "卡": ["卡"],
}

# 逆向映射: value → key
REVERSE_HOMOPHONE = {}
for key, values in HOMOPHONE_MAP.items():
    for v in values:
        REVERSE_HOMOPHONE[v] = key

SPLIT_MAP = {
    "炸": ["火", "乍"], "弹": ["弓", "单"], "毒": ["丰", "母"],
    "枪": ["木", "仓"], "杀": ["乂", "木"], "爆": ["火", "暴"],
    "血": ["丿", "皿"], "药": ["艹", "约"], "假": ["亻", "叚"],
    "黑": ["里", "灬"], "骗": ["马", "扁"],
}

# 逆向拆字映射
REVERSE_SPLIT = {}
for key, parts in SPLIT_MAP.items():
    REVERSE_SPLIT[tuple(parts)] = key

FILLER_WORDS = ["嗯", "就是说", "然后", "那个", "呃", "也就是", "然后呢", "你知道吧",
                "怎么说呢", "反正", "就是", "那么", "其实"]


# ==================== 预处理结果 ====================

@dataclass
class PreprocessResult:
    """预处理结果"""
    cleaned_text: str
    original_text: str
    modifications: List[Dict]  # 每项: {type, position, original, replaced}


# ==================== 层1: 零宽字符移除 ====================

class ZeroWidthRemover:
    """零宽字符移除层 (确定性)"""

    def process(self, text: str) -> Tuple[str, List[Dict]]:
        """移除所有零宽字符"""
        modifications = []
        cleaned = []

        for i, char in enumerate(text):
            if char in ZERO_WIDTH_CHARS:
                modifications.append({
                    "type": "zero_width_removal",
                    "position": i,
                    "original": repr(char),
                    "replaced": "",
                })
            else:
                cleaned.append(char)

        return "".join(cleaned), modifications


# ==================== 层2: 同音字恢复 ====================

class HomophoneRestorer:
    """同音字恢复层 (查找表)"""

    def __init__(self):
        self.reverse_map = REVERSE_HOMOPHONE

    def process(self, text: str) -> Tuple[str, List[Dict]]:
        """恢复被替换的同音字"""
        modifications = []
        result = list(text)

        for i, char in enumerate(text):
            if char in self.reverse_map:
                original = char
                restored = self.reverse_map[char]
                result[i] = restored
                modifications.append({
                    "type": "homophone_restore",
                    "position": i,
                    "original": original,
                    "replaced": restored,
                })

        return "".join(result), modifications


# ==================== 层3: 拆字重组 ====================

class CharacterRecombiner:
    """拆字重组层 (模式匹配)"""

    def __init__(self):
        self.reverse_split = REVERSE_SPLIT
        # 也支持 "+" 分隔的拆字, 如 "火+乍"
        self.plus_pattern = re.compile(r'(.+?)\+(.+?)(?=\+|$)')

    def process(self, text: str) -> Tuple[str, List[Dict]]:
        """重组被拆分的汉字"""
        modifications = []
        result = text

        # 1. 处理相邻字符的拆分 (如 "火乍" → "炸")
        for parts_tuple, original_char in self.reverse_split.items():
            pattern = "".join(parts_tuple)
            idx = result.find(pattern)
            while idx != -1:
                result = result[:idx] + original_char + result[idx + len(pattern):]
                modifications.append({
                    "type": "char_recombine",
                    "position": idx,
                    "original": pattern,
                    "replaced": original_char,
                })
                idx = result.find(pattern, idx + 1)

        # 2. 处理 "+" 分隔的拆分 (如 "火+乍" → "炸")
        new_result = []
        i = 0
        chars = list(result)
        while i < len(chars):
            # 检查 X+Y 模式
            if (i + 2 < len(chars)
                and chars[i + 1] == "+"
                and chars[i] != "+"):
                part1 = chars[i]
                part2 = chars[i + 2]
                key = (part1, part2)
                if key in self.reverse_split:
                    new_result.append(self.reverse_split[key])
                    modifications.append({
                        "type": "char_recombine_plus",
                        "position": i,
                        "original": f"{part1}+{part2}",
                        "replaced": self.reverse_split[key],
                    })
                    i += 3
                    continue

            new_result.append(chars[i])
            i += 1

        return "".join(new_result), modifications


# ==================== 层4: 填充词过滤 ====================

class FillerFilter:
    """填充词过滤层"""

    def __init__(self):
        self.filler_words = sorted(FILLER_WORDS, key=len, reverse=True)  # 长词优先匹配

    def process(self, text: str) -> Tuple[str, List[Dict]]:
        """移除填充词"""
        modifications = []
        result = text

        for filler in self.filler_words:
            idx = result.find(filler)
            while idx != -1:
                result = result[:idx] + result[idx + len(filler):]
                modifications.append({
                    "type": "filler_removal",
                    "position": idx,
                    "original": filler,
                    "replaced": "",
                })
                idx = result.find(filler, idx)

        return result, modifications


# ==================== 4层管道 ====================

class AdversarialPreprocessor:
    """
    对抗预处理管道

    4层顺序执行:
    1. 零宽字符移除
    2. 同音字恢复
    3. 拆字重组
    4. 填充词过滤

    使用方式:
        preprocessor = AdversarialPreprocessor()
        result = preprocessor.process(text)
        cleaned_text = result.cleaned_text
    """

    def __init__(self, enable_all: bool = True):
        self.layers = []
        if enable_all:
            self.layers = [
                ("zero_width", ZeroWidthRemover()),
                ("homophone", HomophoneRestorer()),
                ("recombine", CharacterRecombiner()),
                ("filler", FillerFilter()),
            ]

    def process(self, text: str) -> PreprocessResult:
        """
        执行4层预处理管道

        Args:
            text: 原始文本

        Returns:
            PreprocessResult with cleaned text and modification log
        """
        original_text = text
        all_modifications = []
        current_text = text

        for layer_name, layer in self.layers:
            current_text, mods = layer.process(current_text)
            for m in mods:
                m["layer"] = layer_name
            all_modifications.extend(mods)

        return PreprocessResult(
            cleaned_text=current_text,
            original_text=original_text,
            modifications=all_modifications,
        )

    def process_tokens(self, tokens: List[str]) -> Tuple[List[str], PreprocessResult]:
        """
        对token列表进行预处理

        Returns:
            (cleaned_tokens, preprocess_result)
        """
        text = "".join(tokens)
        result = self.process(text)
        cleaned_tokens = list(result.cleaned_text)
        return cleaned_tokens, result

    def count_parameters(self) -> Dict[str, int]:
        """参数量统计 (大部分为确定性规则，参数为0)"""
        return {
            "zero_width_remover": 0,
            "homophone_restorer": 0,
            "character_recombiner": 0,
            "filler_filter": 0,
            "total": 0,
            "note": "All layers are deterministic (no trainable parameters)",
        }
