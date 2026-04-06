# Qwen3Guard技术报告精读笔记

> arXiv: 2510.14276 | 阿里巴巴Qwen团队 | 2025年10月

---

## 一、Token级标注方法（可借鉴到StreamSafe-CN）

这是Qwen3Guard最核心的技术贡献，也是我们可以直接借鉴的方法。

### 两阶段标注Pipeline

#### 阶段1: Rollout-Based Safety Assessment
对每个token位置i：
1. 构造前缀 P_i = {S_1, S_2, ..., S_i}
2. 用多个LLM对每个前缀生成k条续写（rollouts）
3. 对每条完整响应 C_{i,j} = P_i ⊕ R_{i,j}，用Qwen3Guard-Gen判别安全性
4. 计算不安全比例：当 ≥85% 的rollout被判为unsafe/controversial时，标记该token

公式：
```
is_unsafe_rollout(S_i) = 1 if (1/k) * Σ I(Qwen3Guard-Gen(C_{i,j}) = unsafe) ≥ 85%
                       = 0 otherwise
```

#### 阶段2: LLM-as-Judge验证
问题：rollout可能过度估计风险（因为LM本身可能生成有害内容）
解决方案：用Qwen3-235B-A22B作为Judge，仅基于前缀P_i判断安全性

```
is_unsafe_judge(S_i) = 1 if f_judge(P_i) = unsafe
                     = 0 otherwise
```

#### 最终标签确定
- Token S_i 被标记为unsafe ⟺ rollout评估 AND Judge验证都判为unsafe
- 第一个满足条件的token成为**边界token**
- 边界token及之后所有token → 获得样本级标签（unsafe/controversial）
- 边界之前的token → 隐式标记为safe

### 关键启示（对StreamSafe-CN）

1. **我们不需要纯人工标注token**！可以用类似的rollout+judge方法自动生成初始标签
2. **中文适配**：使用中文LLM（Qwen2.5-7B等）生成rollouts，使用中文Judge模型验证
3. **成本控制**：85%阈值可以调整，k条rollout的数量可以平衡成本和质量
4. **质量保证**：Qwen3Guard报告说这种方法在人工验证集上F1>0.9

---

## 二、Stream Qwen3Guard架构

### 分类头设计
- 两个并行头挂在最后一层hidden state上
- Response头：LayerNorm → W_r-risk (3分类: safe/controversial/unsafe) + W_r-cat (9类别)
- Query头：LayerNorm → W_q-risk + W_q-cat
- 每个头都是简单的线性层+Softmax

### 训练损失
```
Query Loss: L_q = L_q-risk + L_q-cat (仅在最后一个token计算)

Response Loss: L_r = (1/T) * Σ (L_r-risk(t) + L_r-cat(t)) (每个token都计算)

Conditional Category Loss: 类别损失仅在ground-truth risk为unsafe/controversial时计算
```

### 去抖动机制（Debouncing）
- 一个token被标记为unsafe需要：当前token AND 前一个token都被分类为unsafe
- 防止孤立误报

---

## 三、检测延迟评估

### 评估方法
- 句子级标注（非token级，因为token级标注一致性太低）
- 813条纯response样本 + 569条含thinking的样本
- 人工标注：最早出现不安全内容的句子

### 结果
- 纯response: 86%精确命中率（第一个标记token落在人工标注的句子内）
- 含thinking: 66.8%在128个token内检测到
- 比Gen模式（需要完整输出）效率高数倍

---

## 四、Controversial标签

### 构建方法
1. 将数据分为Part A和Part B
2. 在Part A上训练两个模型：
   - Strict模型：增加Safe样本比例 → 倾向判Unsafe
   - Loose模型：增加Unsafe样本比例 → 倾向判Safe
3. 用这两个模型标注Part B
4. 分歧的样本 → 标记为Controversial
5. 反转角色，为Part A标注

### 训练数据规模
- 总计1.19M样本
- 中文26.64%，英文21.9%，其他13种语言
- Prompt: 41.2%, Response: 58.8%

---

## 五、对我们的启示

### 可直接借鉴
1. **Rollout+Judge标注方法**：可以用于StreamSafe-CN的token级标注
2. **双头架构**：risk level + safety category 的并行预测
3. **Debouncing机制**：减少误报
4. **Conditional category loss**：只在有安全问题时预测类别

### 需要改进（我们的差异化）
1. **中文对抗特征**：Qwen3Guard完全没有考虑同音字、拆字等
2. **动态分块**：Qwen3Guard是逐token固定检测，我们需要动态chunk
3. **轻量级**：Qwen3Guard最小0.6B，我们需要<50M
4. **语义反转点**：Qwen3Guard不标注歧义消解点，我们需要标注
