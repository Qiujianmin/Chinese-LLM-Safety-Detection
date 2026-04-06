# LLM流式输出安全检测 (Streaming Safety Detection for LLMs) 文献综述

> 调研时间：2026年4月2日
> 调研范围：2024-2026年最新工作
> 调研重点：流式输出场景下的安全检测、早期拦截、中文支持

---

## 一、核心问题回答

### 1. 有没有专门针对"流式输出"的安全检测工作？

**有，而且该方向在2025-2026年正在快速兴起。** 以下是已发现的专门针对流式输出的安全检测论文：

| 论文简称 | 流式支持 | 中文支持 | 早期拦截 | 发表级别 |
|----------|---------|---------|---------|---------|
| SCM (FineHarm) | 原生流式 | 未提及 | 是 (18% token即可) | NeurIPS 2025 |
| Qwen3Guard-Stream | 原生流式 | 是 (119种语言) | 是 | arXiv 2025 (阿里) |
| Kelp (SLD) | 原生流式 | 未提及 | 是 | arXiv 2025 |
| NExT-Guard | 原生流式 | 未提及 | 是 | arXiv 2026 |
| CSD (C-SafeGen) | 原生流式 | 未提及 | 是 (认证保证) | NeurIPS 2025 |
| SafeDecoding | 解码时干预 | 未提及 | 是 (token级) | ACL 2024 |
| SafeInfer | 解码时干预 | 未提及 | 是 | AAAI 2025 |
| LLMSafeGuard | 解码时集成 | 未提及 | 是 | arXiv 2024 |

### 2. 现有LLM安全检测方法是否考虑了流式场景？

**大多数传统方法未考虑流式场景。** 具体情况：

- **Llama Guard 1/2/3 (Meta)**：设计为对完整输出进行分类，不支持流式/partial检测。需要等待完整回复后才能判断安全性。Llama Guard 3有1B小模型可降低延迟，但仍非原生流式。
- **OpenAI Moderation API**：提供文本和图片审核，但**不原生支持流式输出审核**。社区讨论中也指出输出审核主要是事后反应式的。
- **NVIDIA NeMo Guardrails**：已在工程层面支持流式输出，通过 `stream_async()` 方法在token生成时应用安全护栏，但这是工程框架而非模型层面的创新。
- **BingoGuard (Salesforce, ICLR 2025)**：提供5级风险分类，但仍是对完整输出进行审核，未设计流式检测。

### 3. 有没有工作做"早期拦截"？

**有，且这是2025年的热门方向。** 关键工作：

- **SCM (NeurIPS 2025)**：仅需看到前18%的token即可达到0.95+ macro F1，实现早期拦截。
- **Kelp (arXiv 2025)**：20M参数，每token延迟<0.5ms，实时流式风险检测。
- **Qwen3Guard-Stream**：token级分类头，支持增量文本生成时的实时安全监控。
- **CSD (NeurIPS 2025)**：提供统计学认证的安全保证，基于conformal prediction。

---

## 二、核心论文详细分析

### 论文1：From Judgment to Interference: Early Stopping LLM Harmful Outputs via Streaming Content Monitoring (SCM)

| 项目 | 内容 |
|------|------|
| **标题** | From Judgment to Interference: Early Stopping LLM Harmful Outputs via Streaming Content Monitoring |
| **作者** | Yang Li, Qiang Sheng, Yehan Yang, Xueyao Zhang, Juan Cao |
| **年份/会议** | 2025, NeurIPS 2025 (已接收) |
| **arXiv** | 2506.09996 |

**核心方法：**
- 构建 **FineHarm 数据集**：29K prompt-response对，包含细粒度的token级标注
- 提出 **Streaming Content Monitor (SCM)**：使用双重监督（response级 + token级标签）训练
- SCM跟随LLM的输出流实时判断有害性

**主要贡献：**
- 首次系统性地解决了"训练-推理鸿沟"问题：传统审核器在完整输出上训练，直接用于不完整输出时性能下降
- SCM仅需看到前18%的token即可达到与全量检测相当的0.95+ macro F1
- SCM还可作为伪有害性标注器，用于改进安全对齐（比DPO更好的无害性得分）

**局限性：**
- 是否处理流式输出：**是，这是核心设计**
- 是否支持中文：**未明确提及**，数据集和实验主要基于英文
- 模型级别的流式支持，而非工程框架层面

**与"中文流式安全检测"方向的关系：**
- 这是最直接相关的工作，其SCM架构和FineHarm数据集的构建方法论可直接借鉴
- 需要扩展到中文场景：构建中文版的FineHarm数据集，包含中文有害内容的token级标注
- 关键创新点（双重监督、partial detection）可直接迁移到中文场景

---

### 论文2：Qwen3Guard Technical Report

| 项目 | 内容 |
|------|------|
| **标题** | Qwen3Guard Technical Report |
| **作者** | Haiquan Zhao, Chenhan Yuan, Fei Huang 等 (阿里巴巴Qwen团队) |
| **年份** | 2025年10月 |
| **arXiv** | 2510.14276 |

**核心方法：**
- **Generative Qwen3Guard (Gen)**：将安全分类转化为指令跟随任务，输出三分类（safe/controversial/unsafe）
- **Stream Qwen3Guard (Stream)**：引入token级分类头，在增量文本生成过程中实时监控安全
- 提供0.6B、4B、8B三种参数规模
- 支持119种语言和方言

**主要贡献：**
- 首个同时支持完整审核和流式审核的多语言安全护栏模型
- 提出三级风险标签（安全/争议/不安全），超越简单二分类
- 覆盖119种语言，包括中文
- 开源（Apache 2.0许可）

**局限性：**
- 是否处理流式输出：**是，Stream变体原生支持**
- 是否支持中文：**是，原生支持**
- Stream模式的具体性能指标（如需要多少token才能做出可靠判断）未详细说明
- 作为技术报告，方法论深度有限

**与"中文流式安全检测"方向的关系：**
- **这是目前最接近"中文流式安全检测"目标的现有工作**
- 可作为基线模型（baseline）和对比对象
- 可在其基础上进一步优化中文流式场景下的性能
- 开源权重可直接使用和微调

---

### 论文3：Kelp: A Streaming Safeguard for Large Models via Latent Dynamics-Guided Risk Detection

| 项目 | 内容 |
|------|------|
| **标题** | Kelp: A Streaming Safeguard for Large Models via Latent Dynamics-Guided Risk Detection |
| **作者** | Xiaodan Li, Mengjie Wu, Yao Zhu, Yunna Lv, YueFeng Chen, Cen Chen, Jianmei Guo, Hui Xue |
| **年份** | 2025年10月 |
| **arXiv** | 2510.09694 |

**核心方法：**
- 提出 **Streaming Latent Dynamics Head (SLD)**：利用LM的中间隐藏状态，建模生成序列中风险的时间演化
- 引入 **Anchored Temporal Consistency (ATC) loss**：嵌入"先 benign 后 harmful"的时间先验，确保单调的有害预测
- 提出 **StreamGuardBench**：模型驱动的流式护栏基准，包含文本和视觉语言任务

**主要贡献：**
- 即插即用框架，仅需20M参数
- 每token延迟<0.5ms
- 比SOTA后处理护栏和先前插件探测器平均F1高15.61%
- 同时支持文本和视觉语言模型

**局限性：**
- 是否处理流式输出：**是，核心设计**
- 是否支持中文：**未明确提及**
- 依赖LM的中间隐藏状态，需要访问模型内部（对闭源模型不可用）
- ATC loss的"先 benign 后 harmful"先验假设可能不总是成立

**与"中文流式安全检测"方向的关系：**
- SLD（利用隐藏状态建模风险演化）的方法可借鉴
- ATC loss的设计思路值得参考
- StreamGuardBench基准构建方法可迁移到中文场景

---

### 论文4：NExT-Guard: Training-Free Streaming Safeguard without Token-Level Labels

| 项目 | 内容 |
|------|------|
| **标题** | NExT-Guard: Training-Free Streaming Safeguard without Token-Level Labels |
| **作者** | Junfeng Fang, Nachuan Chen, Houcheng Jiang, Dan Zhang, Fei Shen, Xiang Wang, Xiangnan He, Tat-Seng Chua |
| **年份** | 2026年2月 |
| **arXiv** | 2603.02219 |

**核心方法：**
- 挑战"流式安全必须依赖token级监督训练"的范式
- 利用预训练的 **Sparse Autoencoders (SAEs)** 从后处理护栏的隐藏表示中提取token级风险信号
- 无需任何额外训练或token级标注

**主要贡献：**
- 首个无需训练的流式护栏框架
- 证明了流式安全是well-trained后处理护栏的固有能力
- 超越了基于监督训练的后处理和流式护栏
- 在不同模型、SAE变体和风险场景下表现鲁棒

**局限性：**
- 是否处理流式输出：**是，核心设计**
- 是否支持中文：**未明确提及**
- 依赖公开可用的base LLM的预训练SAE，对特定模型可能有局限
- 2026年2月刚发布，尚未经充分同行评审

**与"中文流式安全检测"方向的关系：**
- 无需训练的思路极大降低了部署门槛
- 如果能获取中文LLM的预训练SAE，可直接应用于中文场景
- 提供了一个非常有竞争力的无训练基线

---

### 论文5：Certified Safe LLM Generation with Claim-Based Streaming Guardrails (CSD/C-SafeGen)

| 项目 | 内容 |
|------|------|
| **标题** | Certified Safe LLM Generation with Claim-Based Streaming Guardrails |
| **作者** | Zhaorun Chen 等 |
| **年份/会议** | 2025, NeurIPS 2025 (Poster) |
| **OpenReview** | nOsEyBGk1I |

**核心方法：**
- 提出 **Claim-based Stream Decoding (CSD)** 算法
- 结合 **conformal analysis** 提供统计学风险保证框架
- 在claim级别（而非token级别）实施流式护栏

**主要贡献：**
- 首个提供认证安全保证的流式解码方法
- 结合conformal prediction提供可量化的安全保证
- 在有效性和效率上超越SOTA安全解码方法

**局限性：**
- 是否处理流式输出：**是，核心设计**
- 是否支持中文：**未明确提及**
- conformal analysis需要校准数据集
- claim级别的粒度可能过于粗粒度

**与"中文流式安全检测"方向的关系：**
- 认证安全保证的思路对实际部署非常有价值
- claim级别的粒度可能在中文中表现不同（中文分词/分句方式不同）
- 可作为提供安全保证的理论框架参考

---

### 论文6：SafeDecoding -- Defending against Jailbreak Attacks via Safety-Aware Decoding

| 项目 | 内容 |
|------|------|
| **标题** | Defending against Jailbreak Attacks via Safety-Aware Decoding |
| **作者** | University of Washington (UW-NSL) |
| **年份/会议** | 2024, ACL 2024 / ICLR 2024 |
| **arXiv** | 2402.08983 |

**核心方法：**
- 训练一个 **安全专家模型**（在原始LLM上用少量安全指令微调）
- 推理时同时使用原始模型和专家模型，构建新的token概率分布
- 偏向安全token的输出概率

**主要贡献：**
- 证明了token级别的安全区分可以在解码时利用
- 不修改原始模型，仅通过解码策略增强安全性
- 开源代码

**局限性：**
- 是否处理流式输出：**部分，在解码时干预但非流式审核**
- 是否支持中文：**未明确提及**
- 需要为每个基础模型训练对应的安全专家模型
- 主要针对越狱攻击，非通用安全检测

**与"中文流式安全检测"方向的关系：**
- 双模型概率融合的思路可借鉴
- 安全专家模型的训练方法可应用于中文场景

---

### 论文7：SafeInfer -- Context Adaptive Decoding Time Safety Alignment

| 项目 | 内容 |
|------|------|
| **标题** | SafeInfer: Context Adaptive Decoding Time Safety Alignment |
| **作者** | Somnath Banerjee, Sayan Layek 等 (IIT Kharagpur) |
| **年份/会议** | 2025, AAAI 2025 |
| **arXiv** | 2406.12274 |

**核心方法：**
- 上下文自适应的解码时安全对齐策略
- 利用RLHF的信号在推理时引导安全生成
- 无需修改原始模型参数

**主要贡献：**
- 在解码时进行安全对齐，不牺牲模型能力
- 上下文自适应，根据查询内容调整安全策略
- 被引用32次，影响力较高

**局限性：**
- 是否处理流式输出：**部分，解码时干预**
- 是否支持中文：**未明确提及**
- 计算开销：需要额外的推理计算

**与"中文流式安全检测"方向的关系：**
- 解码时安全对齐的思路可结合流式检测使用
- 上下文自适应机制对中文场景有意义

---

### 论文8：LLMSafeGuard -- A Framework for Real-time Safeguarding Text Generation

| 项目 | 内容 |
|------|------|
| **标题** | A Framework for Real-time Safeguarding the Text Generation of Large Language Models |
| **作者** | Xinlu Dong, Dingjun Lin, Song Wang, Ahmed E. Hassan |
| **年份** | 2024 (EMNLP 2025相关展示) |
| **arXiv** | 2404.19048 |

**核心方法：**
- 轻量级实时框架，在解码过程中集成外部验证器
- 拒绝不安全输出，允许有效输出通过
- 被动式设计（passive design）

**主要贡献：**
- 平均毒性得分降低29.7%（相比最佳基线）
- 不损害生成文本的语言质量
- 模型无关（model-agnostic）

**局限性：**
- 是否处理流式输出：**是，在解码时实时工作**
- 是否支持中文：**未明确提及**
- 外部验证器的准确性取决于训练数据

**与"中文流式安全检测"方向的关系：**
- 轻量级、模型无关的设计思路值得借鉴
- 外部验证器的集成方式可应用于中文审核模型

---

### 论文9：BingoGuard: LLM Content Moderation Tools with Risk Levels

| 项目 | 内容 |
|------|------|
| **标题** | BingoGuard: LLM Content Moderation Tools with Risk Levels |
| **作者** | Salesforce AI Research, UCLA, Microsoft Research |
| **年份/会议** | 2025, ICLR 2025 |
| **arXiv** | 2503.06550 |

**核心方法：**
- 为11个有害主题制定**每主题严重性评分标准**
- 5级严重性框架（Level 1-5）
- 同时预测二元安全标签和严重性级别

**主要贡献：**
- 超越简单二分类，提供细粒度风险评估
- 为内容审核引入标准化严重性等级
- 覆盖11种有害内容类别

**局限性：**
- 是否处理流式输出：**否，需完整输出**
- 是否支持中文：**未明确提及**
- 严重性评分标准的跨文化适用性存疑

**与"中文流式安全检测"方向的关系：**
- 多级风险分类的思路可借鉴到流式场景
- 中文有害内容的严重性分级标准需要专门设计
- 可作为后处理审核的对比基线

---

### 论文10：Wildflare GuardRail -- A Guardrail Pipeline for Trustworthy LLM Inferences

| 项目 | 内容 |
|------|------|
| **标题** | Bridging the Safety Gap: A Guardrail Pipeline for Trustworthy LLM Inferences |
| **作者** | Shanshan Han, Salman Avestimehr, Chaoyang He (USC) |
| **年份** | 2025年2月 |
| **arXiv** | 2502.08142 |

**核心方法：**
- 结构化的护栏流水线
- 安全检测器（Safety Detector）与OpenAI API相当的性能
- 可适配和可扩展的LLM护栏解决方案

**主要贡献：**
- 在较小数据集上训练的检测器即可达到与OpenAI API相当的性能
- 端到端的护栏流水线设计

**局限性：**
- 是否处理流式输出：**否**
- 是否支持中文：**未明确提及**
- 作为系统/工程论文，算法创新有限

---

### 论文11（辅助参考）：PolyGuard -- Multilingual Safety Moderation

| 项目 | 内容 |
|------|------|
| **标题** | PolyGuard (多语言安全审核工具) |
| **年份** | 2025 |
| **arXiv** | 2504.04377 |

**核心贡献：** 覆盖17种语言（包括中文）的多语言安全审核工具。

**与"中文流式安全检测"方向的关系：** 可参考其多语言安全分类的方法和数据构建。

---

### 论文12（辅助参考）：Benchmarking LLM Guardrails in Handling Multilingual Toxicity

| 项目 | 内容 |
|------|------|
| **标题** | Benchmarking LLM Guardrails in Handling Multilingual Toxicity |
| **年份** | 2024 |
| **arXiv** | 2410.22153 |

**核心贡献：** 系统性地评估了现有护栏在多语言毒性内容上的表现，揭示了非英文语言（包括中文）的覆盖差距。

**与"中文流式安全检测"方向的关系：** 直接揭示了现有方法在中文安全检测上的不足，为研究动机提供支撑。

---

### 论文13（辅助参考）：On Calibration of LLM-Based Guard Models

| 项目 | 内容 |
|------|------|
| **标题** | On Calibration of LLM-Based Guard Models |
| **年份/会议** | 2025, ICLR 2025 |
| **作者** | NUS |
| **链接** | http://www.wanghao.in/paper/ICLR25_LLMGuard.pdf |

**核心贡献：** 研究了Llama Guard 1/2/3等护栏模型的校准问题，评估置信分数是否能真实反映安全风险。

**与"中文流式安全检测"方向的关系：** 流式场景下校准问题更加重要（不完整输出的置信度评估），可参考其校准方法。

---

## 三、工业界工具与框架

### NVIDIA NeMo Guardrails
- **流式支持**：已支持，通过 `stream_async()` 方法
- **机制**：tokens在流式传输的同时应用输出护栏
- **局限**：工程框架层面，非模型创新；主要基于规则和分类器组合
- **文档**：https://docs.nvidia.com/nemo/guardrails/

### OpenAI Moderation API
- **流式支持**：不原生支持流式
- **机制**：事后审核，需完整文本
- **局限**：无法在生成过程中实时干预

### Llama Guard 3 (Meta)
- **流式支持**：不支持
- **机制**：对完整prompt-response对进行安全分类
- **局限**：需等待完整输出，不适合流式场景

---

## 四、研究脉络与趋势总结

### 时间线
```
2024:
  - SafeDecoding (ACL 2024) -- 首次提出解码时安全干预
  - LLMSafeGuard (arXiv) -- 实时外部验证器框架
  - Llama Guard 3 (Meta) -- 事后审核，不支持流式

2025:
  - SafeInfer (AAAI 2025) -- 解码时上下文自适应安全对齐
  - BingoGuard (ICLR 2025) -- 多级风险分类，非流式
  - SCM/FineHarm (NeurIPS 2025) -- 首个原生流式安全检测，18% token早期拦截
  - CSD/C-SafeGen (NeurIPS 2025) -- 认证安全保证的流式解码
  - Qwen3Guard (arXiv, 阿里) -- 首个多语言流式+非流式双模式护栏
  - Kelp (arXiv) -- 基于隐藏状态的流式风险检测，20M参数

2026:
  - NExT-Guard (arXiv) -- 首个无需训练的流式护栏
```

### 技术路线分类

**路线A：模型级流式检测（原生设计）**
- SCM、Qwen3Guard-Stream、Kelp、NExT-Guard
- 特点：训练专门的流式检测器，在token生成过程中实时判断

**路线B：解码时干预（修改生成过程）**
- SafeDecoding、SafeInfer、CSD
- 特点：不额外训练检测器，而是在解码过程中修改token概率偏向安全

**路线C：工程框架（系统集成）**
- NeMo Guardrails、Wildflare GuardRail
- 特点：在系统层面集成现有检测器，提供流式传输支持

### 关键技术要素
1. **Token级标注**：SCM需要FineHarm数据集（29K对，细粒度标注）
2. **双重监督**：response级 + token级标签同时使用（SCM）
3. **隐藏状态利用**：Kelp利用LM中间层隐藏状态
4. **时间建模**：Kelp的ATC loss建模风险的时间演化
5. **无需训练**：NExT-Guard利用SAE避免token级标注
6. **认证保证**：CSD利用conformal prediction提供统计保证

---

## 五、"中文流式安全检测"方向的机会与空白

### 现有空白

1. **中文流式安全检测数据集缺失**
   - FineHarm仅覆盖英文，无中文对应物
   - 需要构建中文的token级安全标注数据集

2. **中文流式检测模型缺失**
   - Qwen3Guard虽然支持中文和流式，但其流式模式在中文上的具体性能未详细报告
   - 其他流式方法（SCM、Kelp、NExT-Guard）均未验证中文场景

3. **中文安全标准适配**
   - BingoGuard的5级严重性框架基于英文安全标准
   - 中文内容安全有独特的法规和文化背景（如中国网络安全法、生成式AI管理办法）

4. **中文特殊语言学挑战**
   - 中文没有词边界（无空格分隔），token化方式不同
   - 有害内容可能使用谐音、拼音、表情符号等变体
   - 中文的一句话可能需要更多token才能表达完整含义，影响早期拦截的时机判断

5. **多模态中文流式安全**
   - Kelp覆盖了视觉语言模型，但未涉及中文
   - 中文场景下图文混合的有害内容检测尚未探索

### 研究机会

1. **构建中文版FineHarm数据集** -- 最大的基础性贡献
2. **训练中文流式安全检测模型** -- 可基于Qwen3Guard-Stream微调
3. **研究中文早期拦截的最优时机** -- 中文18%的token可能不足以表达完整语义
4. **中文安全分级标准** -- 结合中国法规制定多级风险评估
5. **低资源部署** -- 参考Kelp的20M参数和NExT-Guard的无训练方案
6. **中文对抗攻击的流式防御** -- 针对中文特有的绕过手段

---

## 六、参考文献列表

1. Li, Y., Sheng, Q., Yang, Y., Zhang, X., & Cao, J. (2025). From Judgment to Interference: Early Stopping LLM Harmful Outputs via Streaming Content Monitoring. **NeurIPS 2025**. arXiv:2506.09996
2. Zhao, H., Yuan, C., Huang, F. et al. (2025). Qwen3Guard Technical Report. arXiv:2510.14276
3. Li, X., Wu, M., Zhu, Y. et al. (2025). Kelp: A Streaming Safeguard for Large Models via Latent Dynamics-Guided Risk Detection. arXiv:2510.09694
4. Fang, J., Chen, N., Jiang, H. et al. (2026). NExT-Guard: Training-Free Streaming Safeguard without Token-Level Labels. arXiv:2603.02219
5. Chen, Z. et al. (2025). Certified Safe LLM Generation with Claim-Based Streaming Guardrails. **NeurIPS 2025**. OpenReview:nOsEyBGk1I
6. UW-NSL (2024). Defending against Jailbreak Attacks via Safety-Aware Decoding. **ACL 2024**. arXiv:2402.08983
7. Banerjee, S., Layek, S. et al. (2025). SafeInfer: Context Adaptive Decoding Time Safety Alignment. **AAAI 2025**. arXiv:2406.12274
8. Dong, X., Lin, D., Wang, S., & Hassan, A.E. (2024). A Framework for Real-time Safeguarding the Text Generation of Large Language Models. arXiv:2404.19048
9. Yin et al. (2025). BingoGuard: LLM Content Moderation Tools with Risk Levels. **ICLR 2025**. arXiv:2503.06550
10. Han, S., Avestimehr, S., & He, C. (2025). Bridging the Safety Gap: A Guardrail Pipeline for Trustworthy LLM Inferences. arXiv:2502.08142
11. Meta AI. Llama Guard 3 (2024). arXiv:2312.06674
12. PolyGuard (2025). arXiv:2504.04377
13. Benchmarking LLM Guardrails in Handling Multilingual Toxicity (2024). arXiv:2410.22153
14. On Calibration of LLM-Based Guard Models (2025). **ICLR 2025**.
