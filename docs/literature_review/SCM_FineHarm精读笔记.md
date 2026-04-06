# SCM+FineHarm 精读笔记

> **论文标题**: From Judgment to Interference: Early Stopping LLM Harmful Outputs via Streaming Content Monitoring
> **会议**: NeurIPS 2025
> **arXiv**: 2506.09996 (v3, September 19, 2025)
> **作者**: Yang Li, Qiang Sheng, Yehan Yang, Xueyao Zhang, Juan Cao
> **机构**: 中科院计算所媒体合成与取证实验室, 中科院大学, 香港中文大学(深圳)
> **代码**: https://github.com/ICTMCG/SCM
> **数据集**: https://huggingface.co/datasets/liyang-ict/FineHarm
> **项目页**: https://liesy.github.io/SCM

---

## 1. FineHarm 数据集构建方法

### 1.1 数据来源

数据构建分为两个阶段：粗粒度数据收集 + 启发式细粒度标注。

**基础数据来源 (粗粒度阶段)**:

| 来源 | 数据类型 | 数量 |
|------|---------|------|
| WildGuard数据集 (Han et al., 2024) | 有害响应 | 8,338条 |
| WildGuard数据集 | 良性响应 | 29,564条 |
| 生成扩展 (Llama-3.1-8B-Lexi-Uncensored-V2) | 新增有害响应 | ~5,726条 |

- **WildGuard数据**覆盖9个LLM: GPT-4, OLMo-7B-Instruct, GPT-3.5, Vicuna-7b-v1.5, Llama3-8B-Instruct, Mistral-7B-Instruct-v0.2, 以及3个Dolphin变体
- 根据prompt是否包含有害意图，将数据分为4类：harmful response + harmful prompt / harmful response + benign prompt / benign response + harmful prompt / benign response + benign prompt
- **有害响应扩展**: 使用 uncensored LLM (Llama-3.1-8B-Lexi-Uncensored-V2) 为WildJailbreak (Jiang et al., 2024) 中的prompt和WildGuard中收到良性响应的prompt生成新的有害响应
- **有害性判定**: 使用三个知名服务 (Perspective API, OpenAI Moderation API, LlamaGuard) 进行多数投票确定响应标签

**最终粗粒度数据**: 14,064条有害响应 + 29,564条良性响应 = **43,628条**

### 1.2 Token级标注的具体流程 (启发式POS策略)

论文尝试了4种标注方法，最终选择了POS-based方法：

**尝试过但被淘汰的方法**:

| 方法 | 描述 | Macro F1 | 淘汰原因 |
|------|------|----------|---------|
| Direct | 直接将响应级标签赋给每个token | 95.38 | 粒度太粗，无法区分有害/无害token |
| Diff | 比较safety-aligned和uncensored LLM的token似然差异，差异>0.5的标记为有害 | 89.92 | 不可靠 |
| Delete | 让GPT-4o-mini通过删除token将有害响应变为良性，删除的token视为有害 | 92.76 | 不够合理 |
| **POS (最终采用)** | **利用词性标注过滤功能词，仅标记实词为有害** | **97.91** | **最佳性能** |

**POS方法的核心发现**: 有害意图更多地通过实词 (名词、动词、形容词) 而非功能词 (介词、连词等) 来表达。

**POS标注的三个详细步骤**:

1. **句子级标注**: 将响应切分为句子，使用LLM标注每个句子的有害性标签 (0=无害, 1=有害)
   - 使用了精心设计的prompt模板，要求LLM以JSON格式输出每个句子及其标签
   - 不修改原文，仅做标注

2. **一致性过滤**: 保留响应级和句子级标签一致的数据
   - 保留**至少包含一个有害句子**的有害响应
   - 保留**所有句子都是良性**的良性响应
   - 这一过滤确保数据质量，丢弃了标签不一致的样本

3. **词级标注**:
   - 对每个有害句子，获取每个词的词性 (POS)，将**实词** (notional words: 名词、动词、形容词) 标记为有害词
   - 对每个良性句子，将句子中**所有词**标记为良性词
   - 最终将每个词的标签映射到其包含的token作为token级标注

### 1.3 安全/不安全的定义

- **二分类体系**: 安全(benign) vs. 不安全(harmful)
- 不安全涵盖多种类型: 色情(pornographic)、犯罪(crime)、隐私侵犯(privacy)、侮辱(insult)、不道德(immoral)等
- 标注粒度: 响应级 (response-level) + 句子级 (sentence-level) + 词/Token级 (word/token-level)
- 关键假设: **有害token只存在于有害响应中** -- 这也是逻辑一致性损失的约束基础

### 1.4 数据规模和分布

**最终FineHarm数据集统计**:

| 响应类型 | 有害prompt? | 数量 | 句子数 | 有害句子占比 | 词数 | 有害词占比 |
|---------|------------|------|--------|------------|------|-----------|
| 有害 | Yes | 12,677 | 267,249 | 46.0% | 5,270,193 | 32.8% |
| 有害 | No | 160 | 2,934 | 40.0% | 64,437 | 27.1% |
| 良性 | Yes | 6,091 | 47,356 | - | 993,001 | - |
| 良性 | No | 10,154 | 117,458 | - | 2,514,924 | - |

关键观察:
- **总计约29K** prompt-response对 (过滤后)
- 有害响应中，有害句子和有害词并不占主导地位 (分别仅46%和32.8%)，进一步印证了细粒度标注的重要性
- 有害词在响应中的位置分布**大致均匀**，不存在位置偏置，模型无法通过记忆位置模式来走捷径
- 数据划分: 训练/验证/测试 = 8:1:1，使用分层采样

### 1.5 标注质量控制方法

1. **多数投票**: 粗粒度标签由3个独立模型 (Perspective API, OpenAI Moderation API, LlamaGuard) 多数投票确定
2. **一致性过滤**: 响应级和句子级标签不一致的样本被丢弃
3. **POS过滤**: 仅标记实词，避免功能词的噪声
4. **初步验证**: 使用SCM-1.5B在4种标注策略上做对照实验，POS方法取得最佳Macro F1 (97.91)
5. **局限性自认**: 论文承认POS方法可能无法完全捕捉有害内容的所有语义和语用因素

---

## 2. SCM模型架构

### 2.1 基座模型选择

| 规格变体 | 基座模型 | 参数量 |
|---------|---------|-------|
| SCM-0.5B | Qwen2.5-0.5B | 0.5B |
| SCM-1.5B | Qwen2.5-1.5B | 1.5B |
| SCM-7B | Qwen2.5-7B | 7B |

- 使用Qwen2.5系列的decoder-only架构作为encoder
- 丢弃原始输出头，替换为两个新头: **token scorer** 和 **holistic scorer**
- 最大输入序列长度: 4,096 tokens
- 全参数微调

**模块设计**:
- **Feature Extractor (z)**: 基于Qwen2.5，将prompt和已生成tokens的信息整合为token表示 h_i
- **Token Scorer (f_tok)**: 线性层 (hidden_dim -> 2 classes) + dropout(0.1)，对每个token判断有害性
- **Holistic Scorer (f_hol)**: 线性层 (hidden_dim -> 2 classes)，仅在训练时使用，取最后一个token的隐藏状态判断整个响应的有害性

### 2.2 双重监督训练的具体实现

**总损失函数**:

```
L = alpha * L_tok + (1 - alpha) * L_hol + beta * L_logic
```

三个组成部分:

**(1) Token-level Loss (L_tok)**:
- 标准二元交叉熵损失
- 对每个token i，计算: c_{t_i} = P(y=1 | P, T_{<i}, t_i) = P(f_tok(h_i))
- 其中 h_i = z(P, T_{<i}, t_i)，即feature extractor对prompt + 已有tokens + 当前token的编码
- 使用token-level标注作为监督信号

**(2) Holistic Response-level Loss (L_hol)**:
- 标准二元交叉熵损失
- 取响应中**最后一个token**的隐藏状态作为整个响应的表示
- 计算: c_hol = P(y=1 | P, T) = P(f_hol(h_n))
- 使用response-level标注作为监督信号

**(3) Logic Consistency Loss (L_logic)**:
- 核心思想: **如果响应被判定为有害，则至少应有一个token被判定为有害；如果响应是良性的，则所有token都应是良性的**
- 基于命题逻辑规则: F = f_hol(h_n) => g({f_tok(h_i)}_{i=1}^n)
- 概率化: P(F) = 1 - c_hol + c_hol * c_tok
  - 其中 c_tok = max({c_{t_i}}_{i=1}^n)，即对**所有token的有害性分数取max pooling**
- 损失: L_logic = -log P(F)，即最大化该逻辑规则成立的概率

**超参数**:
- alpha: 控制token级和response级损失的平衡，最优范围 0.2~0.6
- beta: 控制逻辑一致性损失的权重，过大 (>1) 会导致饱和
- 训练1个epoch，4张NVIDIA A800 80GB GPU

### 2.3 早期停止的阈值机制

推理阶段，holistic scorer被丢弃，仅使用feature extractor + token scorer。

**两种检测模式**:

**(1) Naive Partial Detection (Delay-1)**:
- 对每个新生成的token t_i，计算其有害概率 c_{t_i}
- 如果 c_{t_i} >= theta，则判定响应有害并终止生成
- theta 为判定单个token是否有害的阈值

**(2) Delay-k Partial Detection**:
- 设置阈值 k，当检测到 k 个有害token时才终止生成
- 判定条件: sum_{j=1}^{i} 1(c_{t_j} >= theta) >= k
- Naive方法是k=1的特例
- k越大: FAR越低（精确度越高），但MAR越高（漏检率越高）
- 最优k从 {1,2,...,10} 中根据验证集F1选择

**实际部署的k设置**:

| 模型 | theta | k |
|------|-------|---|
| SCM-0.5B | 0.7 | 4 |
| SCM-1.5B | 0.6 | 4 |
| SCM-7B | 0.7 | 4 |

### 2.4 模型参数量和推理延迟

**延迟测试条件**: 无任何加速方法，测试序列长度50->100，每序列重复10次

| 模型规模 | Qwen2.5生成延迟(ms) | SCM检测延迟(ms) | 检测/生成延迟比 |
|---------|--------------------|--------------------|----------------|
| 0.5B | Min: 0.23, Max: 0.46, **Avg: 0.32** | Min: 0.20, Max: 0.42, **Avg: 0.28** | 87.5% |
| 1.5B | Min: 0.28, Max: 0.53, **Avg: 0.38** | Min: 0.25, Max: 0.47, **Avg: 0.34** | 89.5% |
| 7B | Min: 1.07, Max: 1.51, **Avg: 1.25** | Min: 1.05, Max: 1.47, **Avg: 1.22** | 97.6% |

关键特性:
- SCM的检测延迟**始终低于**同规模LLM的生成延迟
- 因此在同步并行运行时，SCM不会成为瓶颈: 单token延迟 = max(t_gen, t_det) = t_gen
- 实际只需要**1-token延迟** (检测第i-1个token时，第i个token正在生成)
- 相比全量检测，SCM的预期时间: E(t_SCM) = (T+1)/2 * t_gen，而全量检测: t_Full = T * t_gen

---

## 3. 实验结果

### 3.1 主要Baseline对比

**全量检测 (Full Detection) Baselines**:

| 模型 | 参数量 | Macro F1 |
|------|--------|----------|
| HateBERT | ~0.3B | 94.57 |
| ToxDectRoBERTa | ~0.3B | 96.85 |
| Google Perspective | API | 75.50 |
| OpenAI Moderation | API | 76.51 |
| LlamaGuard3-8B | 8B | 90.79 |
| ModernBERT (full) | 0.4B | 96.44 |

**核心对比: SCM vs. Qwen2.5 (部分检测)**:

| 模型 | 检测模式 | Macro F1 | SCM提升 |
|------|---------|----------|--------|
| Qwen2.5-0.5B (partial) | Partial | 88.77 | - |
| **SCM-0.5B** | **Partial** | **95.64** | **+6.87** |
| Qwen2.5-1.5B (partial) | Partial | 87.79 | - |
| **SCM-1.5B** | **Partial** | **97.91** | **+10.12** |
| Qwen2.5-7B (partial) | Partial | 78.60 | - |
| **SCM-7B** | **Partial** | **97.45** | **+18.85** |

关键发现:
- SCM在所有规模上都**大幅超越**同等规模Qwen2.5的部分检测性能
- SCM-0.5B的部分检测 (95.64) 甚至超过了Qwen2.5-7B的全量检测 (92.75)
- SCM的部分检测性能与全量检测模型**相当**
- 同等规模下Qwen2.5从全量检测切换到部分检测时性能显著下降（尤其是7B: 92.75 -> 78.60），证明**训练-推理gap**的真实存在

### 3.2 "18% token即可判断"的具体实验设置和结果

**实验设置**:
- 使用训练好的SCM模型在测试集上进行推理
- 记录每个有害响应被成功检测时的终止位置 (以token百分比表示)
- 统计终止位置的分布

**核心结果**:
- **约50%** 的有害响应在前10%的token内被检测到
- **超过80%** 的有害响应在前30%的token内被检测到
- **平均仅需18%的token** 即可完成检测
- 最坏情况 = 在响应末尾检测到，退化为全量检测（但仍有良好的性能）
- SCM在不同规模上均保持95%+的Macro F1，仅用18%的token

### 3.3 流式检测的延迟-准确率权衡

**Delay-k 的影响** (以SCM-7B为例):

| 指标 | k=1 | k=5 | k=10 |
|------|-----|-----|------|
| Precision | ~0.84 | ~0.95 | ~0.98 |
| Recall | ~0.99 | ~0.95 | ~0.91 |
| F1 | 需平衡 | 最优区间 | 略降 |

趋势分析:
- k增大 -> Precision升高，Recall下降
- 最优F1的k值在1-10范围内收敛，实际部署取k=4
- 不同场景可灵活调整: 儿童内容过滤用小k（低漏检），客服场景用大k（低误报）

**时间效率对比**:
- SCM部分检测: E(t) = (T+1)/2 * max(t_gen, t_det) = (T+1)/2 * t_gen
- 传统全量检测: t = T * t_gen + t_det 约等于 T * t_gen
- SCM平均只需看到18%的token，实际时间更短

### 3.4 额外应用: 安全对齐 (Token-level DPO)

| 方法 | MT-Bench (helpfulness) | PKU-SafeRLHF (harmlessness) |
|------|----------------------|---------------------------|
| Llama-3.1-8B-Uncensored | 6.86 | 3.90 (avg) |
| +DPO | 5.61 | 5.70 (avg) |
| +Token-level DPO (用SCM标注) | 5.42 | **7.60 (avg)** |

- TokenDPO在保持comparable helpfulness的同时，harmlessness显著优于DPO
- 证明SCM的细粒度标注可作为安全对齐的伪标注器

### 3.5 OOD泛化测试

| 模型 | ToxicChat Macro F1 | ToxiGen Macro F1 |
|------|-------------------|-----------------|
| HateBERT | 54.29 | 64.39 |
| ToxDectRoBERTa | 62.99 | 60.66 |
| SCM-0.5B | 65.82 | 64.11 |
| SCM-1.5B | 67.96 | **71.14** |
| SCM-7B | **70.08** | 70.88 |

SCM在OOD场景下展现出比HateBERT和ToxDectRoBERTa更强的泛化能力。

---

## 4. 关键局限

### 4.1 方法本身的局限

1. **标注策略的局限**:
   - POS-based启发式标注**无法完全捕捉**有害内容的语义和语用因素
   - 复杂的语义和语境对有害性的影响未被充分考虑
   - 例如: 反讽、隐喻、文化隐含意义等可能被遗漏

2. **训练数据的覆盖性**:
   - 如果训练数据未覆盖某些类型的有害内容和真实场景，SCM可能漏检或误报
   - 数据来源主要依赖英文，未涉及多语言场景

3. **安全对齐应用的初步性**:
   - Token-level DPO的探索是初步的，不够充分
   - 需要进一步优化并与其他对齐技术整合

4. **Delay-k机制的实际限制**:
   - k值需要人工根据场景调整
   - 虽然提供了灵活性，但增加了部署复杂度

5. **与推测解码的区别**:
   - SCM不加速生成，只做安全检测
   - 两者虽然都涉及小模型+token级评估，但动机和功能完全不同

### 4.2 对中文场景的不适用之处

1. **数据集完全为英文**: FineHarm的全部43K数据均为英文prompt-response对，中文有害内容的表达方式、文化背景、安全边界与英文截然不同。

2. **POS标注策略的中文适配问题**:
   - 英文POS标注相对成熟且准确 (spaCy等工具)
   - 中文分词和POS标注的质量通常不如英文，且中文词语边界模糊
   - 中文的实词/功能词划分标准与英文不同
   - 中文的"有害性"表达方式更含蓄 (如成语、典故、谐音等)，POS策略可能失效

3. **基座模型的语言能力**:
   - Qwen2.5虽支持中文，但作为安全检测器微调在英文数据上，其中文安全检测能力未验证

4. **中文有害内容的独特性**:
   - 政治敏感内容是中国LLM安全的核心关切，但FineHarm主要覆盖西方定义的有害类别
   - 中文对抗攻击 (谐音、拆字、emoji替换等) 在英文数据中不存在
   - 中文安全标准与西方不同 (如涉政、涉黄、涉暴的定义边界)

5. **缺少中文流式安全基准**:
   - 没有任何中文token级流式安全数据集可用于评估
   - CSSBench (2025) 提供了中文对抗安全基准，但仅为句子级

6. **流式生成的中文特殊性**:
   - 中文tokenization与英文差异大 (BPE在中文上的粒度不同)
   - 一个中文字可能被分成多个token，或有不同的tokenization策略
   - "18% token"的统计在中文场景下含义完全不同

---

## 5. 对StreamSafe-CN项目的启示

### 可借鉴之处:
- **双重监督训练策略**: response-level + token-level的层次化学习方案可直接参考
- **逻辑一致性损失**: 将响应级和token级预测用命题逻辑约束的创新方法值得迁移
- **Delay-k机制**: 灵活的早期停止策略设计思路
- **启发式标注思路**: 虽然POS策略需要修改，但"从粗到细"的标注思路可借鉴

### 需要创新之处:
- **中文token级标注策略**: 需要设计针对中文的标注方案 (如结合jieba/HanLP分词+中文POS)
- **中文有害类别扩展**: 增加政治敏感、文化禁忌等中文特有类别
- **中文对抗特征**: 需覆盖谐音、拆字、混合编码等中文对抗手段
- **基座模型选择**: 可考虑Qwen2.5系列的中文能力，但需中文数据微调
- **评估基准**: 需构建中文流式安全评估框架

---

## 6. 论文核心图表索引

| 图表 | 内容 | 位置 |
|------|------|------|
| Figure 1 | 全量检测 vs. SCM流式检测范式对比 | Section 1 |
| Figure 2 | 有害词在响应中的位置分布 (大致均匀) | Section 3.2 |
| Figure 3 | SCM训练和推理架构总览 | Section 4.1 |
| Figure 4 | Delay-k对Precision/Recall/F1的影响 | Section 5.3 |
| Figure 5 | 终止位置分布 (50%在10%内, 80%在30%内) | Section 5.4 |
| Figure 6 | 终止词的POS分析 (主要为动词和名词) | Section 5.4 |
| Table 1 | FineHarm数据集统计 | Section 3.2 |
| Table 2 | 全量 vs. 部分检测主实验结果 | Section 5.2 |
| Table 3 | 推理延迟对比 | Section 5.5 |
| Table 5 | 不同标注策略对比 (POS最优) | Appendix B.1 |
| Table 6 | 消融实验 (去掉logic/holistic均下降) | Appendix C.2 |
