# 文献综述：流式文本处理、动态分块与在线检测算法

> 调研时间：2026年4月2日
> 调研范围：2020-2026年相关工作
> 调研目标：为"动态Chunking流式安全检测"方向提供文献基础

---

## 目录

1. [流式文本处理经典方法](#1-流式文本处理经典方法)
2. [动态窗口大小的文本分类方法](#2-动态窗口大小的文本分类方法)
3. [基于状态机/RNN的流式内容审核方法](#3-基于状态机rnn的流式内容审核方法)
4. [增量式文本分类最新进展](#4-增量式文本分类最新进展)
5. [流式场景下的早期决策方法](#5-流式场景下的早期决策方法)
6. [总结与对"动态Chunking流式安全检测"的启示](#6-总结与启示)

---

## 1. 流式文本处理经典方法

### 1.1 Dynamic Chunking and Selection (DCS)

| 项目 | 内容 |
|------|------|
| **标题** | Dynamic Chunking and Selection for Reading Comprehension of Extremely Long Texts |
| **作者** | 多位作者 |
| **年份/会议** | ACL 2025 (63rd Annual Meeting) |
| **链接** | https://aclanthology.org/2025.acl-long.1538.pdf |

**核心方法：** 提出Dynamic Chunking and Selection (DCS)机制，通过动态分段长文本来帮助LLM处理超长上下文。该机制能够根据文本内容和语义自动决定分块边界，并选择最相关的块进行阅读理解。

**主要贡献：**
- 首次在LLM长文本理解场景中引入动态分块策略
- 在长序列理解和检索任务上显著提升性能
- 同时维持语言模型的困惑度(perplexity)

**局限性：**
- 主要面向离线长文档理解，未考虑实时流式场景
- 分块决策的计算开销在极端实时场景下可能成为瓶颈

**与"动态Chunking流式安全检测"的关系：** 该论文的动态分块思想可直接借鉴到流式安全检测中——将流式输入文本动态分为语义完整的chunk，对每个chunk进行安全评估。

---

### 1.2 AutoChunker: 结构化文本分块与评估

| 项目 | 内容 |
|------|------|
| **标题** | AutoChunker: Structured Text Chunking and its Evaluation |
| **作者** | Arihant Jain, Purav Aggarwal, Anoop Saladi |
| **年份/会议** | ACL 2025 (Industry Track) |
| **链接** | https://aclanthology.org/2025.acl-industry.69.pdf |

**核心方法：** 采用自底向上(bottom-up)的文本分块方法，结合文档结构感知与噪声消除。利用树形文档表示进行结构化的动态分块。

**主要贡献：**
- 提出了基于五个核心原则的分块评估框架（噪声减少、完整性、上下文一致性等）
- 克服了传统静态分块的局限性
- 在工业场景下验证了结构化动态分块的有效性

**局限性：**
- 依赖文档结构信息（HTML/Markdown标记），对纯文本流适应性有限
- 主要优化RAG场景，未考虑安全检测的特殊需求

**与"动态Chunking流式安全检测"的关系：** 其评估框架（尤其是噪声减少和上下文一致性）可为流式安全检测中的chunk质量评估提供参考标准。

---

### 1.3 H-Net: 动态分块端到端层次化序列建模

| 项目 | 内容 |
|------|------|
| **标题** | Dynamic Chunking for End-to-End Hierarchical Sequence Modeling |
| **作者** | Sukjun Hwang, Brandon Wang, Albert Gu |
| **年份/会议** | 2025, arXiv:2507.07955 |
| **链接** | https://arxiv.org/abs/2507.07955 |

**核心方法：** 提出H-Net，第一个真正的端到端、无tokenizer的语言模型。核心是动态分块机制(dynamic chunking mechanism)，能够自动学习内容依赖和上下文依赖的分割策略，与模型其余部分联合训练。基于SSM(State Space Model)编码器/解码器构建层次化网络。

**主要贡献：**
- 消除了对固定tokenizer的依赖，实现了从字节级别的端到端建模
- 单阶段字节级H-Net性能超越基于BPE token的Transformer
- 多阶段层次结构在中文、代码、DNA序列上展现显著优势（数据效率提升近4倍）
- 无需启发式或显式监督即可学到有意义的、数据依赖的分块策略

**局限性：**
- 训练资源需求大
- 主要在语言建模任务上验证，未在分类/检测任务上评估
- 层次化结构增加了推理延迟

**与"动态Chunking流式安全检测"的关系：** **高度相关。** H-Net的动态分块机制直接证明了"可学习的、内容感知的分块"是可行的。其层次化架构可以启发我们设计多粒度的流式安全检测系统——底层快速扫描，高层精细判断。SSM的线性时间复杂度也适合流式处理。

---

### 1.4 层次化RNN中Chunking结构的涌现

| 项目 | 内容 |
|------|------|
| **标题** | The Emergence of Chunking Structures with Hierarchical RNN |
| **作者** | 多位作者 |
| **年份/会议** | Computational Linguistics (MIT Press), Vol. 51, Issue 3, 2025 |
| **链接** | https://direct.mit.edu/coli/article/51/3/815/125288/ |

**核心方法：** 提出层次化循环神经网络(HRNN)，建模词到短语(chunk)和短语到句子的组合关系。通过无监督解析器预训练HRNN，使chunking结构从层次化语言建模中自然涌现。

**主要贡献：**
- 证明了chunking结构可以在无显式监督下从层次化RNN中涌现
- 无监督解析器预训练的HRNN显著提升了最佳无监督基线
- 为语言学中的chunking现象提供了计算模型

**局限性：**
- 主要关注语言学结构发现，非面向实际应用
- 层次化RNN的训练效率低于Transformer变体

**与"动态Chunking流式安全检测"的关系：** HRNN的"流式、逐步处理"特性天然适合流式安全检测场景。chunking结构涌现的机制可启发自适应分块策略的设计。

---

## 2. 动态窗口大小的文本分类方法

### 2.1 TSW-GNN: 双滑动窗口图神经网络

| 项目 | 内容 |
|------|------|
| **标题** | Integration of Global and Local Information for Text Classification (TSW-GNN) |
| **作者** | 多位作者 |
| **年份/会议** | Neural Computing and Applications (Springer), 2022 |
| **链接** | https://dl.acm.org/doi/abs/10.1007/s00521-022-07727-y |

**核心方法：** 提出Two Sliding Windows Graph Neural Network (TSW-GNN)，使用双滑动窗口机制同时捕获全局和局部文本信息。动态调整全局窗口大小以适配不同文本特征。

**主要贡献：**
- 通过双窗口机制解决了语料级图方法的局限性
- 动态全局窗口大小在六个数据集上验证了有效性
- 在文档级图上实现了更好的词交互建模

**局限性：**
- 基于图的方法在流式场景中需要重新构建图，延迟较高
- 动态窗口策略的搜索空间有限

**与"动态Chunking流式安全检测"的关系：** 双窗口思想可迁移为"当前检测窗口 + 历史上下文窗口"的双窗口安全检测架构。

---

### 2.2 OLTW-TEC: 在线学习滑动窗口文本分类器集成

| 项目 | 内容 |
|------|------|
| **标题** | OLTW-TEC: Online Learning with Sliding Windows for Text Classifier Ensembles |
| **作者** | Lipianina, Honcharenko, Bodyanskiy |
| **年份/会议** | Frontiers in Artificial Intelligence, 2024 |
| **链接** | https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2024.1401126/full |

**核心方法：** 将滑动窗口技术与分类器集成相结合，在在线学习框架中动态适应不断演变的虚假信息策略。分类准确率达到93%。

**主要贡献：**
- 面向虚假信息检测的在线学习框架
- 滑动窗口 + 集成方法实现概念漂移适应
- 在真实虚假信息数据集上验证了有效性

**局限性：**
- 滑动窗口大小需要预设，未实现真正的动态调整
- 集成方法增加了推理延迟

**与"动态Chunking流式安全检测"的关系：** 滑动窗口 + 在线学习的组合是流式安全检测的基础范式。可结合动态chunking来改进窗口大小的固定限制。

---

## 3. 基于状态机/RNN的流式内容审核方法

### 3.1 Red Flag Token: 生成式LLM有害性检测

| 项目 | 内容 |
|------|------|
| **标题** | A Generative Approach to LLM Harmfulness Detection with Special Red Flag Tokens |
| **作者** | Sophie Xhonneux, David Dobre, Mehrnaz Mofakhami, Leo Schwinn, Gauthier Gidel |
| **年份/会议** | ICLR 2025 |
| **链接** | https://arxiv.org/abs/2502.16366 |

**核心方法：** 在LLM词汇表中引入特殊token `<rf>`（red flag），通过微调使模型在任何时刻检测到有害内容时自动生成该token。将LLM本身转化为生成式有害性分类器，在对话的每个时间步都进行检测。

**主要贡献：**
- 首次提出将有害性检测内嵌到LLM生成过程中的方法
- 模型可以在生成过程的任意位置标记有害内容
- 对采样攻击、预填充攻击、长上下文攻击和SFT攻击均展现增强的鲁棒性
- 仅微弱影响生成分布，保持模型实用性
- 与外部分类器组合时降低相关失败率

**局限性：**
- 需要修改LLM本身（添加特殊token并微调）
- 属于模型内部安全方案，不适用于黑盒API场景
- 训练数据需要token级别的有害性标注

**与"动态Chunking流式安全检测"的关系：** **高度相关。** Red Flag Token的思想可视为一种"内嵌式状态标记"——模型在生成流中以token为单位做出安全性判断。这与流式检测的"逐chunk判断"在精神上一致。可启发设计：在chunk级别设置类似的"安全标记"机制，而非仅依赖完整输出后的分类。

---

### 3.2 AdaCoRe: 自适应内容限制

| 项目 | 内容 |
|------|------|
| **标题** | Adaptive Content Restriction for Large Language Models via Suffix Optimization |
| **作者** | 多位作者 |
| **年份/会议** | 2025, arXiv:2508.01198 |
| **链接** | https://arxiv.org/abs/2508.01198 |

**核心方法：** 提出Suffix Optimization (SOP)方法，通过优化一个短后缀(suffix)附加到用户提示中，在不修改模型参数的前提下抑制LLM生成受限内容。

**主要贡献：**
- 首个无需修改模型参数即可限制LLM输出特定内容的方法
- 自适应的、用户可定制的限制策略
- 实现简单，即插即用

**局限性：**
- 后缀优化可能被对抗攻击绕过
- 对不同模型架构需要重新优化后缀
- 可能影响正常生成的流畅性

**与"动态Chunking流式安全检测"的关系：** 提供了一种"不修改模型、仅通过外部手段控制输出"的思路，与流式检测中"在LLM外部部署独立监控模块"的架构设计理念一致。

---

## 4. 增量式文本分类最新进展

### 4.1 DCL: 双对比学习框架

| 项目 | 内容 |
|------|------|
| **标题** | Dual Contrastive Learning Framework for Incremental Text Classification |
| **作者** | 多位作者 |
| **年份/会议** | EMNLP 2023 (Findings) |
| **链接** | https://aclanthology.org/2023.findings-emnlp.15/ |

**核心方法：** 提出双对比学习(DCL)框架，通过任务特定的对比注意力机制学习任务特定知识，增强跨任务表示的可迁移性。解决类别增量式文本分类中的灾难性遗忘问题。

**主要贡献：**
- 首次将双对比学习应用于增量文本分类
- 任务特定注意力机制有效区分类别知识
- 在多个基准数据集上超越基线方法

**局限性：**
- 需要维护历史类别的样本（exemplar）
- 对任务间差异较大的场景效果下降

**与"动态Chunking流式安全检测"的关系：** 在流式安全检测中，攻击模式不断演变，属于典型的增量学习场景。DCL框架可启发设计"安全类别增量"系统，在新攻击类型出现时更新检测器而不遗忘旧模式。

---

### 4.2 漂移感知增量深度学习集成

| 项目 | 内容 |
|------|------|
| **标题** | Semi-Supervised Short Text Stream Classification Based on Drift-Aware Incremental Deep Learning |
| **作者** | Peipei Li 等（合肥工业大学） |
| **年份/会议** | IEEE TKDE 2025 |
| **DOI** | 10.1109/TKDE.2025.3605389 |
| **链接** | https://www.computer.org/csdl/journal/tk/2025/11/11146935/29GBzT6bTEc |

**核心方法：** 提出基于漂移感知(drift-aware)的增量深度学习集成方法，结合半监督学习处理短文本流。在概念漂移环境下进行增量更新。

**主要贡献：**
- 将概念漂移检测与深度增量学习结合
- 半监督策略处理标签稀缺问题
- 集成方法提升了对漂移的适应性

**局限性：**
- 主要面向短文本，对长文本流式处理未做优化
- 集成方法增加计算和存储开销

**与"动态Chunking流式安全检测"的关系：** **直接相关。** 漂移感知机制可用于检测安全威胁模式的变化（如新型jailbreak策略的出现），触发检测模型的动态更新。短文本流的处理方式也与LLM输出chunk的处理高度相似。

---

### 4.3 RiverText: 流式文本增量词嵌入工具库

| 项目 | 内容 |
|------|------|
| **标题** | RiverText: A Python Library for Training and Evaluating Incremental Word Embeddings from Text Data Streams |
| **作者** | Universidad de Chile (DCC) 研究团队 |
| **年份/会议** | ACM SIGIR 2023 / arXiv更新版 2025 |
| **链接** | https://github.com/dccuchile/rivertext |

**核心方法：** 基于River在线学习库构建，提供增量式Word2Vec、GloVe、FastText等词嵌入模型的训练与评估框架。

**主要贡献：**
- 首个系统化的流式文本增量词嵌入工具库
- 支持多种嵌入架构和概念漂移适应方法
- 提供统一的评估基准

**局限性：**
- 仅提供词嵌入层，不含完整的分类管道
- 工具性质，方法创新有限

**与"动态Chunking流式安全检测"的关系：** 可作为流式安全检测系统的底层嵌入组件，为动态chunk提供实时更新的语义表示。

---

### 4.4 自适应文本流分类的模型更新

| 项目 | 内容 |
|------|------|
| **标题** | Effective Model Update for Adaptive Classification of Text Streams in Distributed Learning |
| **作者** | Kim, Lim 等 |
| **年份/会议** | MDPI Sensors, 2022 |
| **链接** | https://www.mdpi.com/1424-8220/22/23/9298 |

**核心方法：** 在分布式学习环境中提出动态模型更新方法，处理文本流的概念漂移。采用模块化模型适配策略进行在线学习。

**主要贡献：**
- 分布式场景下的文本流自适应分类
- 动态模型更新策略应对概念漂移
- 模块化设计支持灵活部署

**局限性：**
- 分布式通信开销
- 仅验证了特定领域的文本流

**与"动态Chunking流式安全检测"的关系：** 在多租户LLM服务场景中，分布式部署安全检测器是自然选择，该工作的模型更新策略可直接参考。

---

## 5. 流式场景下的早期决策方法

### 5.1 SCM: 流式内容监控与早期停止（最核心论文）

| 项目 | 内容 |
|------|------|
| **标题** | From Judgment to Interference: Early Stopping LLM Harmful Outputs via Streaming Content Monitoring |
| **作者** | Yang Li, Qiang Sheng, Yehan Yang, Xueyao Zhang, Juan Cao |
| **年份/会议** | NeurIPS 2025 |
| **链接** | https://arxiv.org/abs/2506.09996 |

**核心方法：**
- 构建**FineHarm数据集**：29K prompt-response对，包含token级别的细粒度有害性标注
- 提出**Streaming Content Monitor (SCM)**：以即插即用方式与LLM输出流并行运行
  - 每个生成步获取最新token，提供有害性判断
  - 使用**双重监督**(dual supervision)训练：response级别标签 + token级别标签
  - 当被标记为有害的token数达到阈值时，触发早期停止
- SCM在仅看到**前18%的token**时即达到0.95+的macro F1，与完整检测性能相当
- SCM还可作为伪有害性标注器，用于改进安全对齐（效果优于DPO）

**主要贡献：**
- **首次系统性地解决LLM输出的流式部分检测问题**
- 构建了首个token级别细粒度有害性标注数据集
- 双重监督训练范式弥合了训练-推理差距
- 将流式检测与安全对齐形成闭环

**局限性：**
- SCM需要token级标注数据，标注成本高
- 阈值设定需要平衡检测速度与准确率
- 目前仅在英文数据上验证
- SCM本身是一个额外模型，增加了系统复杂度

**与"动态Chunking流式安全检测"的关系：** **高度相关——是该方向最直接的参考文献。** SCM本质上是一个"逐token的流式安全检测器"，其核心发现（18% token即可准确判断）为动态chunking提供了重要启示：chunk大小可以很小即可做出安全决策。双重监督的训练范式可直接迁移到chunk级别的安全检测训练中。

---

### 5.2 SS3与tau-SS3: 渐进式文本分类框架

| 项目 | 内容 |
|------|------|
| **标题** | SS3: A Text Classification Framework for Simple and Effective Early Risk Detection |
| **作者** | Sergio Burdisso 等 (CIFASIS/UNSL, 阿根廷) |
| **年份/会议** | arXiv 2019 / CLEF eRisk系列竞赛 |
| **链接** | https://arxiv.org/abs/1905.08772 |

| 项目 | 内容 |
|------|------|
| **标题** | tau-SS3: A Text Classifier with Dynamic N-grams for Early Risk Detection over Text Streams |
| **作者** | Sergio Burdisso 等 |
| **年份/会议** | Pattern Recognition Letters, 2020 |
| **链接** | https://arxiv.org/abs/1911.06147 |

**核心方法：**
- **SS3 (Smoothness, Significance, Sanction)**：一种监督学习分类器，天然支持增量式/流式分类
  - 逐chunk读取文本，逐步更新分类置信度
  - 在读取部分文本后即可触发预警
  - 内在可解释——生成词级和类别级解释
- **tau-SS3**：SS3的扩展，支持在文本流上动态识别变长n-gram模式

**主要贡献：**
- 开创了"渐进式文本分类"方向
- 在CLEF eRisk心理健康早期检测任务中表现优异
- tau-SS3的动态n-gram机制使流式模式识别更加灵活
- 提供Python实现库PySS3

**局限性：**
- 基于传统机器学习，未利用深度语义表示
- 在大规模数据上的可扩展性未充分验证
- 主要面向社交媒体文本流，对LLM输出流未做适配

**与"动态Chunking流式安全检测"的关系：** **高度相关。** SS3是流式渐进分类的思想先驱。其"逐chunk更新置信度"的框架直接对应"动态chunking + 安全评分逐步更新"的设计思路。tau-SS3的动态n-gram机制启发在chunk级别提取变长安全敏感模式。

---

### 5.3 早期手势检测中的受控CTC方法

| 项目 | 内容 |
|------|------|
| **标题** | Early Gesture Detection in Untrimmed Streams: A Controlled CTC Approach |
| **作者** | 多位作者 |
| **年份/会议** | Pattern Recognition (ScienceDirect), 2024 |
| **链接** | https://www.sciencedirect.com/science/article/pii/S0031320324004849 |

**核心方法：** 在未裁剪的视频流中进行在线动作检测，使用受控CTC(Connectionist Temporal Classification)方法，特别关注"尽早做出决策"——在流式数据中尽可能早地触发检测。

**主要贡献：**
- 将CTC从离线扩展到在线早期检测场景
- 提出了衡量检测"早熟性"的指标
- 在交互系统中验证了低延迟检测的可行性

**局限性：**
- 面向视频动作检测，非文本领域
- 早期决策与准确率的权衡需要仔细调参

**与"动态Chunking流式安全检测"的关系：** 其"受控CTC + 早期检测"的方法论可迁移到文本流：在流式文本中将安全/不安全视为CTC的对齐标签，学习在哪个chunk位置触发"不安全"判断。

---

## 6. 总结与启示

### 6.1 文献全景图

| 方向 | 核心论文 | 年份 | 会议/期刊 | 关键思想 |
|------|---------|------|----------|---------|
| **动态分块** | H-Net (Dynamic Chunking) | 2025 | arXiv | 可学习的内容感知分块 |
| **动态分块** | AutoChunker | 2025 | ACL Industry | 结构化分块 + 评估框架 |
| **动态分块** | DCS | 2025 | ACL | 长文本动态分块与选择 |
| **层次化RNN** | HRNN Chunking | 2025 | Computational Linguistics | chunking结构涌现 |
| **动态窗口** | TSW-GNN | 2022 | Neural Computing & Applications | 双滑动窗口 + 动态大小 |
| **在线学习** | OLTW-TEC | 2024 | Frontiers in AI | 滑动窗口 + 集成学习 |
| **增量分类** | DCL | 2023 | EMNLP Findings | 双对比学习抗遗忘 |
| **增量分类** | Drift-Aware Ensemble | 2025 | IEEE TKDE | 漂移感知 + 半监督 |
| **流式工具** | RiverText | 2023 | SIGIR | 增量词嵌入工具库 |
| **流式监控** | SCM (FineHarm) | 2025 | **NeurIPS** | **token级流式安全检测** |
| **早期决策** | SS3 / tau-SS3 | 2019-2020 | PRL / CLEF eRisk | 渐进式分类框架 |
| **生成式检测** | Red Flag Token | 2025 | **ICLR** | 内嵌有害性标记 |
| **内容限制** | AdaCoRe | 2025 | arXiv | 后缀优化控制输出 |
| **早期检测** | Controlled CTC | 2024 | Pattern Recognition | 流式早期动作检测 |

### 6.2 对"动态Chunking流式安全检测"的核心启示

**启示1：动态分块是可行的且有效的**
- H-Net证明了可学习的、内容感知的分块策略可以端到端训练
- DCS和AutoChunker展示了动态分块在下游任务中的实际价值
- 建议：设计一个可学习的chunk边界预测模块，与安全分类器联合训练

**启示2：早期决策已有成熟范式**
- SCM证明了在仅18% token处即可达到完整检测的准确率
- SS3提供了渐进式置信度更新的经典框架
- 建议：采用"逐chunk累积安全分数 + 动态阈值触发"的架构

**启示3：增量学习应对攻击演化**
- 漂移感知增量学习(TKDE 2025)和DCL(EMNLP 2023)提供了概念漂移下的模型更新策略
- 建议：在安全检测器中集成概念漂移检测，当新型攻击模式出现时触发增量更新

**启示4：token级 vs chunk级检测的融合**
- SCM采用token级检测，粒度最细但计算量大
- Red Flag Token将检测嵌入模型内部，但要求模型访问权限
- 建议：设计"粗粒度chunk快速筛选 + 细粒度token精确确认"的多级检测架构

**启示5：双重监督训练范式**
- SCM的双重监督(response级 + token级)成功弥合了训练-推理差距
- 建议：在动态chunking场景中使用"文档级安全标签 + chunk级安全标签"的双重监督

### 6.3 建议的研究方向

1. **可学习的动态Chunk边界预测器**：借鉴H-Net的动态分块机制，训练一个轻量级的chunk边界预测模块
2. **Chunk级别的流式安全监控器**：扩展SCM的思路，从token级检测提升到chunk级检测
3. **渐进式安全评分 + 自适应阈值**：结合SS3的渐进分类思想和SCM的早期停止机制
4. **概念漂移感知的安全检测更新**：集成漂移检测机制，实现在线模型更新
5. **多粒度层次化检测**：底层快速扫描(大chunk)，高层精细判断(小chunk/token)

---

## 参考文献链接

- [H-Net: Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955)
- [AutoChunker: ACL 2025](https://aclanthology.org/2025.acl-industry.69/)
- [DCS: Dynamic Chunking and Selection, ACL 2025](https://aclanthology.org/2025.acl-long.1538.pdf)
- [HRNN Chunking, Computational Linguistics 2025](https://direct.mit.edu/coli/article/51/3/815/125288/)
- [TSW-GNN, Neural Computing and Applications 2022](https://dl.acm.org/doi/abs/10.1007/s00521-022-07727-y)
- [OLTW-TEC, Frontiers in AI 2024](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2024.1401126/full)
- [DCL: Dual Contrastive Learning, EMNLP 2023 Findings](https://aclanthology.org/2023.findings-emnlp.15/)
- [Drift-Aware Incremental DL, IEEE TKDE 2025](https://www.computer.org/csdl/journal/tk/2025/11/11146935/29GBzT6bTEc)
- [RiverText, SIGIR 2023](https://github.com/dccuchile/rivertext)
- [SCM: From Judgment to Interference, NeurIPS 2025](https://arxiv.org/abs/2506.09996)
- [SS3, arXiv 2019](https://arxiv.org/abs/1905.08772)
- [tau-SS3, Pattern Recognition Letters 2020](https://arxiv.org/abs/1911.06147)
- [Red Flag Token, ICLR 2025](https://arxiv.org/abs/2502.16366)
- [AdaCoRe, arXiv 2025](https://arxiv.org/abs/2508.01198)
- [Early Gesture Detection, Pattern Recognition 2024](https://www.sciencedirect.com/science/article/pii/S0031320324004849)
- [Effective Model Update for Text Streams, MDPI Sensors 2022](https://www.mdpi.com/1424-8220/22/23/9298)
