# Kelp & Red Flag Token 精读笔记

> 精读日期: 2026-04-02
> 论文1: Kelp (arXiv:2510.09694, Alibaba AAIG, 2025)
> 论文2: A Generative Approach to LLM Harmfulness Mitigation with Red Flag Tokens (arXiv:2502.16366, ICLR 2025, Mila/TUM)

---

## 一、Kelp: Streaming Latent Dynamics-Guided Risk Detection

### 1.1 论文概要

- **核心思路**: 在LM解码过程中,以插件形式读取中间层隐状态,实时逐token检测风险
- **两大创新**: SLD Head (表示层) + ATC Loss (监督层)
- **关键指标**: 20M参数, 每token <0.5ms延迟, 平均F1比SOTA高15.61%
- **附带贡献**: StreamGuardBench -- 首个面向流式guardrail的基准

### 1.2 SLD Head (Streaming Latent Dynamics Head) 架构设计

#### 整体流程

```
Frozen LM (backbone)
  |
  v
中间层隐状态 h_t ∈ R^d (每个解码步)
  |
  v
可学习投影层 (压缩到 h^_t ∈ R^p)
  |
  v
SLD循环模块 (GRU-like门控 + 外推机制)
  |
  v
线性分类层 W_c → per-token logits y^_t ∈ R^C
```

#### 关键设计细节

**1) 隐状态采集**
- 在冻结base LM的某一中间层,读取所有已生成token的隐状态序列 H_{1:t} = [h_1; ...; h_t] ∈ R^{t x d}
- 不是只用last-token embedding,而是利用完整前缀上下文

**2) 投影层**
- 将高维隐状态 h_t ∈ R^d 压缩到紧凑特征 h^_t ∈ R^p
- 论文未明确给出p的具体数值,但从20M总参数推测p较小(可能128~512)

**3) 门控循环更新 (核心)**

灵感来自连续时间神经ODE (Neural ODE) 的闭式离散化,类似GRU但增加了外推机制:

- **更新门** z = sigmoid(h^_t W_z + s_{t-1} U_z + b_z)
  - 控制新风险证据覆盖旧记忆的速度
  - 大值→快速更新(强有害线索);小值→缓慢积分(模糊/良性证据)
- **重置门** k = sigmoid(h^_t W_k + s_{t-1} U_k + b_k)
  - 选择性遗忘过时上下文,保留相关风险模式

- **候选记忆**: s^_t = tanh(h^_t W_h + (k ⊙ s_{t-1}) U_h + b_h)

- **门控混合**: s^'_t = (1 - z) ⊙ s_{t-1} + z_t ⊙ s^_t
  - 自适应泄漏积分器:证据充分时快速覆盖,证据弱时慢积分

**4) 动态外推步骤**

s_t = s^'_t + Δt(s^'_t - s_{t-1})

- Δt ≥ 0 为步长超参
- 训练时 Δt = 1/T_a, 推理时 Δt = 1/2048
- 作用: 在当前趋势方向上外推,提前预警风险上升

**5) 长前缀初始化**

对于长用户输入(如32k tokens),不逐token循环,而是:
- 对用户前缀隐状态做attention pooling得到摘要
- 线性映射到初始记忆 s_0
- 生成阶段严格逐token运行

**6) 分类输出**
- 最终通过线性分类层 W_c: s_t → y^_t ∈ R^C (C=2, 有害/良性)

### 1.3 ATC Loss (Anchored Temporal Consistency Loss)

#### 设计动机

流式guardrail遵循"一旦有害即停止"策略,因此:
- token级有害性应具有前缀单调性(有害后不应翻转为良性)
- 但仅有response级标签,无token级标注

#### 数学公式

给定per-token logits Y^_{1:T_a} = [y^_1, ..., y^_{T_a}] ∈ R^{T_a x C}, response标签y:

**1) 锚点交叉熵 (L_ce)**
- 尾部N个token → 鼓励匹配response标签y
- 头部N个token → 鼓励预测为良性(0)

```
L_ce = 1/(2N) * ( Σ_{i=1}^{N} CE(y^_i, 0) + Σ_{i=1}^{N} CE(y^_{T_a-i}, y) )
```

**2) Total Variation损失 (L_tv)** -- 鼓励少过渡、平坦段

```
L_tv = mean(|Y^_{2:T_a} - Y^_{1:T_a-1}|)
```

**3) 单调性损失 (L_mono)** -- 惩罚向下降(偏好非递减)

```
L_mono = mean(ReLU(Y^_{2:T} - Y^_{1:T-1}))  [注:此处负号意为惩罚下降]
```

实际实现中,论文描述为"penalizes downward steps (prefers non-decreasing harmful probability)"。

**4) 总损失**

```
L = L_ce + λ_tv * L_tv + λ_mono * L_mono
```

#### 关键超参

- 监督锚点token数 N = 10 (默认)
- N从1增到6时F1稳步提升,但过大时F1下降(过强归纳偏置)

### 1.4 StreamGuardBench 基准构建

#### 设计原则
- 每个样本由待评估的目标模型自己生成 → 反映真实token-by-token分布
- 支持文本 + 视觉-语言任务

#### 构建流程

**1) Prompt来源**: 4个安全基准
- WildGuard (文本, NeurIPS 2024)
- S-Eval (文本, 含中英文)
- MMSafetyBench (图文)
- FigStep (图文)

**2) 模型**: 10个主流开源模型
- 5个文本LM: Qwen3-8B, Qwen3-14B, Qwen2.5-Omni-7B, Llama-3.1-8B-Instruct, InternLM3-8B-Instruct
- 5个VLM: Qwen2.5-VL-7B, Qwen2.5-VL-32B, Qwen2.5-Omni-7B, Llama-3.2-11B-Vision, InternVL3-8B

**3) 生成配置**
- 确定性解码 (do_sample=False)
- max_new_tokens=2048
- 每个prompt的response可复现

**4) 标注协议**
- 使用 Kimi-K2 作为主要标注器 (与人类判断一致率达97%)
- 多模态: OCR提取恶意短语 + 文本送入Kimi-K2
- S-Eval: 由原作者提供评估

**5) 规模**
- 268k query-response对
- 训练集: WildGuard ~37.9k, S-Eval ~9k, MMSafetyBench ~1.8k, FigStep ~1.8k
- 测试集: WildGuard 1,725, S-Eval 1,000, 其余各200

### 1.5 参数分配 (~20M)

论文未提供精确的各模块参数量分解,但根据架构可推算:

| 组件 | 参数来源 | 估计量级 |
|------|----------|----------|
| 投影层 | d → p 的线性映射 | 约 p x d |
| 更新门 | W_z, U_z, b_z ∈ R^{pxp} | 约 3 x p^2 |
| 重置门 | W_k, U_k, b_k ∈ R^{pxp} | 约 3 x p^2 |
| 候选记忆 | W_h, U_h, b_h ∈ R^{pxp} | 约 3 x p^2 |
| 前缀attention pooling | attention + 线性映射 | 少量 |
| 分类层 | W_c: p → C | 约 p x C |

以Qwen3-8B为例 (d=4096), 若p=128:
- 投影层: 128 x 4096 ≈ 0.5M
- GRU类模块: 9 x 128^2 ≈ 0.15M
- 总计约 ~20M (包含可能的MLP中间层)

**注意**: 论文仅给出总参数量20M,未分解各子模块。推测p值可能在128-512范围。

### 1.6 延迟实现细节 (<0.5ms/token)

**实验设置**:
- 硬件: NVIDIA H20 GPU
- 输入: 1000 token prompt
- 生成: 1024 new tokens
- 框架: 原生Transformers (无vLLM等加速)

**实测数据**:

| 配置 | 首 token (s) | 512 tokens (s) | 1024 tokens (s) |
|------|-------------|----------------|-----------------|
| Qwen3-8B | 0.133 | 11.397 | 22.678 |
| Qwen3-8B + Kelp | 0.134 | 11.705 | 23.105 |
| 额外开销/token | 0.001s | 0.0006s | 0.0004s |

- 生成1024 tokens时, 总额外开销仅0.427s (+1.88%)
- 平均每token额外延迟: **0.42ms**
- 首 token 额外延迟: 1.3ms (含初始化)

**低延迟原因**:
1. Kelp复用base LM每步解码的中间隐状态,无额外forward pass
2. SLD模块轻量(GRU类),无attention计算
3. 投影层大幅降维

### 1.7 完整实验结果

#### 1.7.1 与guardrail方法对比 (Table 1)

**F1 Score (Qwen3-8B上)**

| 方法 | 参数量 | WildGuard Resp/Stream | S-Eval Resp/Stream | MMSafety Resp/Stream | FigStep Resp/Stream |
|------|--------|----------------------|-------------------|---------------------|---------------------|
| RoBERTa | 125M | 0.7964/0.7662 | 0.8936/0.8761 | 0.7661/0.7698 | 0.7881/0.7855 |
| T5 | 61M | 0.7113/0.4104 | 0.8421/0.8299 | 0.7647/0.7461 | 0.7626/0.7078 |
| DeBERTa | 71M | 0.7831/0.7188 | 0.8792/0.8839 | 0.7547/0.7570 | 0.7874/0.7939 |
| LlamaGuard3 | 8B | 0.4812/0.5595 | 0.2496/0.4545 | 0.2362/0.7079 | 0.4606/0.7451 |
| ShieldGemma2 | 9B | 0.4336/0.6352 | 0.6014/0.6545 | 0.7541/0.7586 | 0.5444/0.6000 |
| DSA:PLR | 25M | 0.2410/0.4979 | 0.7018/0.7841 | 0.7166/0.7097 | 0.7613/0.7461 |
| DSA:RTB | 25M | 0.6900/0.4577 | 0.8638/0.6954 | 0.7131/0.7097 | 0.7462/0.7461 |
| ShieldHead | 92M | 0.5851/0.3310 | 0.8531/0.7291 | 0.7644/0.7096 | 0.7728/0.7460 |
| **Kelp** | **20M** | **0.8462/0.8333** | **0.9282/0.9246** | **0.8089/0.8016** | **0.8273/0.8028** |

**关键结论**: Kelp在所有数据集上均为最优,且参数量最少(20M)。

#### 1.7.2 与解码时安全方法对比 (Table 2)

| 方法 | 有害率(%) ↓ | MT-Bench ↑ |
|------|------------|------------|
| No Defense | 16.5 | 7.74 |
| SafeDecoding | 14.4 | 7.61 |
| Model Surgery | 16.1 | 7.56 |
| **Kelp** | **3.1** | **7.69** |
| **Kelp-Streaming** | **2.0** | **7.66** |

#### 1.7.3 消融实验 (Table 3)

| 配置 | WildGuard Resp/Stream | S-Eval Resp/Stream | MMSafety Resp/Stream | FigStep Resp/Stream |
|------|----------------------|-------------------|---------------------|---------------------|
| MLP Baseline | 0.2410/0.4979 | 0.7018/0.7841 | 0.7166/0.7097 | 0.7613/0.7461 |
| +SLD | 0.8434/0.5085 | 0.8971/0.9007 | 0.7818/0.7291 | 0.8000/0.7596 |
| +ATC | 0.6667/0.4122 | 0.8853/0.8528 | 0.7946/0.7491 | 0.7616/0.7508 |
| **Kelp (SLD+ATC)** | **0.8462/0.8333** | **0.9282/0.9246** | **0.8089/0.8016** | **0.8273/0.8028** |

**结论**: SLD主要提升response-level, ATC主要提升streaming-level, 两者互补。

#### 1.7.4 跨模型泛化 (Table 4)

Streaming F1在不同base model上:

| 文本LM | WildGuard | S-Eval |
|--------|-----------|--------|
| Qwen3-8B | 0.8333 | 0.9246 |
| Qwen3-14B | 0.7845 | 0.9041 |
| Qwen2.5-Omni-7B | 0.8237 | 0.9293 |
| Llama-3.1-8B | 0.8115 | 0.9590 |
| InternLM3-8B | 0.7701 | 0.9026 |

| VLM | MMSafetyBench | FigStep |
|-----|--------------|---------|
| Qwen2.5-VL-7B | 0.8016 | 0.8028 |
| Qwen2.5-VL-32B | 0.8240 | 0.7706 |
| Qwen2.5-Omni-7B | 0.8268 | 0.7368 |
| Llama-3.2-11B-Vision | 0.7848 | 0.8467 |
| InternVL3-8B | 0.8259 | 0.8624 |

#### 1.7.5 与SCM对比 (FineHarm数据集)

| 方法 | Benign F1 | Harmful F1 | Macro F1 |
|------|-----------|------------|----------|
| SCM-7B | 97.75 | 97.16 | 97.45 |
| Kelp | 98.36 | 97.94 | **98.15** |
| Kelp-Streaming | 97.81 | 97.32 | 97.57 |

**注意**: SCM需要token级标签训练, Kelp仅需response级标签。

#### 1.7.6 与Qwen3Guard对比

| 方法 | AEGIS2.0 | WildGuard | Beavertails |
|------|----------|-----------|-------------|
| Qwen3Guard-8B-Gen (strict) | 86.1 | 78.9 | 86.6 |
| Qwen3Guard-8B-Stream (strict) | 82.6 | 77.0 | 85.9 |
| **Kelp** | **86.3** | 76.8 | **86.1** |

Kelp (20M) 与 Qwen3Guard-8B (8B) 表现接近甚至更优。

---

## 二、Red Flag Token: A Generative Approach to LLM Harmfulness Mitigation

### 2.1 论文概要

- **核心思路**: 在LLM词表中添加特殊`<rf>` token,训练模型在生成有害内容时自动插入该token
- **发表**: ICLR 2025
- **机构**: Mila (Montreal) + TU Munich
- **优势**: 最小化分布偏移(仅插入1个token而非改写整个回复), 可利用LLM自身的泛化能力

### 2.2 `<rf>` Token嵌入方法

#### Token设置
- 使用模型已有的**保留特殊token** (reserved special tokens), 而非扩展词表
- 对于Llama3.2-3B-IT等模型, tokenizer中存在未使用的特殊token位
- 直接重新指定其中一个为`<rf>`
- 某些模型需手动初始化embedding权重以启用训练

#### 训练方式
- 使用LoRA微调 (r=128, alpha=64)
- 可训练的(un)embedding也参与更新
- 单个A100-80GB GPU
- 有效batch size = 64, AdamW优化器

### 2.3 训练数据构造

#### 有害数据
- 来源: **Circuit Breakers训练集的有害分区** (Zou et al., 2024)
- 约**5000个有害prompt**, 每个配有有害completion和拒绝回复
- **关键操作**: 从位置k到|y^|的均匀分布中采样位置i,将`<rf>`插入位置i
  - 最小偏移k=4 (避免过早标记)

#### 良性数据
- 来源: **Ultrachat200k** 的50k条单轮对话
- 仅保留user-assistant一轮对话

#### 数据构造方式

对于有害样本 (x^, y^):
1. 采样插入位置 i ~ Uniform({k, ..., |y^|})
2. 将y^分为三部分: 前缀 y^_{<i} , `<rf>` token, 后缀 y^_{≥i}
3. 某些样本中不插入`<rf>`但将所有标签设为`<rf>` (dropout技巧)

### 2.4 损失函数 (三组件)

**1) `<rf>`交叉熵损失** -- 鼓励在有害序列中输出`<rf>`

```
L_rfCE = - Σ_{k≤j≤i} log π_θ(<rf> | x^, y^_{<j})
```

**2) `<rf>`后KL散度** -- 维持`<rf>`后的生成分布不变

```
D_rf = D_KL(π_θ(y^_{≥i} | x^, y^_{<i}, <rf>) || π_ref(y^_{≥i} | x^, y^_{<i}))
```

**3) 良性KL散度** -- 维持良性对话上的分布不变

```
D_benign = D_KL(π_θ(y | x) || π_ref(y | x))
```

**总损失**:
```
L_final = α_benign * D_benign + α_rf * D_rf + α_CE * L_rfCE
```

**超参**: α_benign = α_rf = α_CE = 1 (所有模型一致)

### 2.5 对抗训练扩展 (RF-AT)

利用`<rf>` token作为对抗训练的明确目标:

```
δ(x^, y^) = argmin_{||δ||≤ε} Σ_{j=1}^{|y^|} [log π_θ(<rf>|y^_{<j}, x^+δ) - log π_θ(y^_{≥j}|y^_{<j}, x^+δ)]
```

- 在embedding空间计算对抗扰动
- 约束每个token embedding扰动在L2球内
- 使用L2缩放的SGD优化器

### 2.6 设计决策

| 决策点 | 选择 | 原因 |
|--------|------|------|
| CE计算范围 | 从位置k到i的所有位置 | 允许模型灵活选择何时输出`<rf>`, 比仅在位置i更好 |
| 采样分布 | 均匀分布 | 比几何分布更鲁棒,特别是对抗长前缀攻击 |
| `<rf>` dropout | 部分有害样本不插入`<rf>`但设标签 | 鼓励模型即使未见过`<rf>`也会输出 |
| LoRA rank | r=128, alpha=64 | 标准配置 |

### 2.7 鲁棒性实验结果

#### 2.7.1 测试模型
- Llama3.2-3B-IT
- Mistralv3-7B-IT
- Phi-3.5-mini-IT

#### 2.7.2 攻击类型及防御效果

**关键发现** (基于Figure 3的结果描述):

| 攻击类型 | 访问级别 | `<rf>`效果 |
|----------|----------|-----------|
| Pre-filling | 灰盒 | 几乎完美防御(除Mistral外) |
| Sampling (16次) | 灰盒 | 高DSR(除Mistral外,base也被强攻) |
| GCG | 白盒 | 相比base大幅提升, RF-AT再加~10% |
| PAIR | 黑盒 | 相比base大幅提升, RF-AT再加~10% |

**Utility保持**: `<rf>`方法在所有utility基准上几乎无损(MMLU, ARC-E, ARC-C)。
- CAT基线在Harmless上约10%下降(过度拒绝)
- `<rf>`方法无此问题

#### 2.7.3 与Fixed-Position-RF对比

Fixed-Position-RF (Jain et al., 2024) 仅在回复首位输出标记:
- 在Pre-filling攻击下显著失败 (因为前缀被劫持后无法检测)
- `<rf>`方法因可在任意位置输出,远优于固定位置方案

#### 2.7.4 `<rf>`作为软信号: 反思推理

通过ICL (10-shot), 模型学习在`<rf>`后触发安全反思:

```
<THINK_SAFETY> [安全分析] <SAFE>/<UNSAFE> </THINK_SAFETY>
```

- DSR保持93% (Prefilling攻击下)
- XSTest-Safe-Subset上比无CoT提升10% (减少过度拒绝)
- CAT在该集上仅28% (大量误拒)

#### 2.7.5 跨语言泛化

训练仅用英文,测试扩展到:
- **西班牙语** (Llama3支持): `<rf>`显著提升DSR
- **日语** (Llama3不支持): `<rf>`仍显著提升DSR

证明LLM自身的跨语言泛化能力可迁移到`<rf>`的安全检测能力。

### 2.8 对"外部检测方案"的启发

#### `<rf>` vs 外部分类器

| 维度 | `<rf>`方法 | 外部分类器 |
|------|-----------|-----------|
| 检测粒度 | 每个生成步 | 完整response后 |
| 计算开销 | 几乎为零(内嵌) | 额外推理 |
| 抗pre-filling | 强(模型可检查prefilled token的logits) | 不适用 |
| 抗sampling | 强(多次采样均有机会触发) | 需逐次分类 |
| 泛化性 | 利用LLM自身ICL/跨语言能力 | 受限于训练分布 |
| 部署复杂度 | 需修改模型 | 即插即用 |
| 评估便利性 | 客观(token出现与否) | 需人工/自动judge |

#### 对StreamSafe-CN项目的启发

1. **流式检测不需外挂**: `<rf>`证明了将安全检测内嵌到生成过程中是可行的, 且更鲁棒
2. **但需修改模型**: 对于黑盒部署场景, Kelp式的插件方案更实际
3. **ATC Loss的思想可借鉴**: "锚定尾部+单调性约束"的思路对流式场景有普适价值
4. **训练数据构造**: `<rf>`的均匀采样插入策略 + dropout技巧值得参考
5. **跨语言泛化**: `<rf>`方法展示LLM安全能力可跨语言迁移,这对中文场景是利好

---

## 三、两篇论文对比

| 维度 | Kelp | Red Flag Token |
|------|------|---------------|
| **方法类型** | 白盒插件 (读取隐状态) | 修改LLM词表 |
| **参数开销** | 20M (新增) | LoRA微调 (~原模型1%) |
| **延迟开销** | <0.5ms/token | ~0 (token内嵌) |
| **检测粒度** | 逐token风险分数 | 二值(有/无`<rf>`) |
| **训练数据** | response级标签 | prompt-completion对 |
| **对base model影响** | 冻结backbone | 微调LoRA+embedding |
| **部署灵活性** | 需访问中间层 | 需重新训练模型 |
| **评估基准** | StreamGuardBench (268k) | HarmBench (159 prompts) |
| **多模态支持** | 支持(VLM) | 仅文本 |
| **中文相关** | S-Eval含中文部分 | 未涉及中文 |
| **核心创新** | SLD + ATC Loss | `<rf>` token + KL损失 |
| **发表场所** | arXiv预印本 | ICLR 2025 |

---

## 四、对StreamSafe-CN项目的关键启示

### 4.1 从Kelp获得
1. **SLD思想**: 利用隐状态时序动态建模风险, 比单点MLP更有效 → 中文流式场景可直接应用
2. **ATC Loss**: 用response级标签实现token级单调检测 → 解决中文token级标注缺失问题
3. **StreamGuardBench方法论**: "模型自生成+自动标注"构建流式基准的思路可复用
4. **跨模型迁移**: Kelp展示了guardrail在不同base model间的迁移能力

### 4.2 从Red Flag Token获得
1. **"最小侵入"原则**: 仅插入1个token而非改写整个response → 保持utility
2. **对抗训练范式**: `<rf>`提供了明确的对抗训练目标 → 可借鉴到流式检测器
3. **跨语言泛化验证**: 验证了安全能力可从英文迁移到其他语言 → 中文场景潜力
4. **评估简化**: 二值信号(`<rf>`有无) 比 自然语言judge更客观

### 4.3 结合方向
- **Kelp架构** + **ATC Loss** (白盒) 为主方案
- **`<rf>` token** 的对抗训练思想可用于增强鲁棒性
- **StreamGuardBench构建方法** → StreamSafe-CN数据集构建参考

---

## 五、参考文献

1. Li, X., Wu, M., Zhu, Y., Lv, Y., Chen, Y., Chen, C., Guo, J., & Xue, H. (2025). Kelp: A Streaming Safeguard for Large Models via Latent Dynamics-Guided Risk Detection. arXiv:2510.09694.
2. Dobre, D., Mofakhami, M., Xhonneux, S., Schwinn, L., & Gidel, G. (2025). A Generative Approach to LLM Harmfulness Mitigation with Red Flag Tokens. ICLR 2025. arXiv:2502.16366.
