# 06 监督微调（SFT）

> 从基座模型到指令跟随模型：数据构建、训练策略与 MoE 微调的特殊问题。

---

## 6.1 SFT 的目标

预训练之后，模型具备强大的语言能力，但不会"回答问题"——它的输出分布反映了训练语料的统计特性，而非人类的指令跟随期望。SFT（Supervised Fine-Tuning）填补这一鸿沟。

**SFT 的核心目标**：
1. **格式对齐**：学会对话格式（User/Assistant 轮次）
2. **指令遵循**：理解并执行用户的请求
3. **拒绝能力**：学会拒绝不当请求（与 RLHF 配合更有效）
4. **风格适配**：调整回答的语言风格、详细程度等

与预训练不同，SFT 是**有监督学习**——使用人工标注或高质量合成的 $(指令, 回答)$ 对进行训练。损失函数仍是 NTP，但**只在回答部分计算梯度**（见 §6.4）。

---

## 6.2 指令数据构建

数据是 SFT 的核心——数据质量远胜数量。

### 6.2.1 数据格式

| 格式 | 代表 | 特点 |
|------|------|------|
| **Alpaca** | `{"instruction": "...", "input": "...", "output": "..."}` | 单轮问答，最早被广泛使用 |
| **ShareGPT** | 多轮对话 JSON | 包含完整多轮对话，广泛应用于开源模型 |
| **ChatML** | `<|im_start|>system\n...<|im_end|>\n...` | 结构化角色标签，支持 system/user/assistant |
| **Messages** | OpenAI API 格式 | 标准化 message 列表（role + content） |

### 6.2.2 人工标注 vs 合成数据

| 维度 | 人工标注 | 合成数据 |
|------|---------|---------|
| **成本** | 高（每条约 $0.5-5） | 低 |
| **质量** | 高（受标注者水平影响） | 参差不齐（受教师模型影响） |
| **多样性** | 有限（标注者偏好分布窄） | 高（可指定 prompt 模板） |
| **规模** | 万级 | 百万级 |
| **典型应用** | LLaMA 2 RLHF 偏好数据 | Alpaca, OpenHermes, UltraChat |

**当前最佳实践**：两者结合。用合成数据快速覆盖广度，人工数据校准质量。

### 6.2.3 数据多样性

数据的多样性比数量更重要。LIMA（Zhou et al., 2023）的实验表明：**1000 条高质量多样化数据 = 50000 条普通数据**。

高质量 SFT 数据涵盖的维度：
- **任务类型**：问答、写作、总结、翻译、代码、推理等
- **难度级别**：简单（单步）、中等（多步推理）、困难（需要专业知识）
- **输出长度**：短回答（1-3 句）、中长度（段落）、长回答（多段）
- **语言**：中文、英文、代码中英文混合等
- **多轮 vs 单轮**：混合比例

（参考：Zhou et al., 2023, "LIMA: Less Is More for Alignment" [2305.11206]）

### 6.2.4 数据质量筛选

**自动化筛选方法**：

| 方法 | 核心思想 | 代表性工作 |
|------|---------|-----------|
| **困惑度过滤** | 去掉模型困惑度过低的样本（太简单、可能已被记忆） | — |
| **InstaQA** | 用 LLM 生成答案 → 另一 LLM 判断质量 → 筛选 | Chen et al., 2024 |
| **Deita** | 基于易难度打分进行数据选择 | Liu et al., 2024 |
| **数据难易度评分** | 复杂度、领域特异性、推理步骤数等指标 | — |
| **指令逆转** | 从回答反向生成指令，评估指令-回答对齐度 | AutoIF |

---

## 6.3 数据质量 > 数量

### 6.3.1 LIMA 假设

> "A model's knowledge and capabilities are largely learned during pretraining, while alignment teaches it which subdistribution of formats to use."

意思是：**预训练学知识，SFT 学格式**。如果这个假设成立，SFT 只需要少量高质量样例来"教会"模型交互格式即可。

实证上，LIMA 用 1000 条数据达到或接近 GPT-3.5 的水平，但后续研究表明这个结论对**复杂推理任务不完全适用**——SFT 数据中包含推理过程和步骤分解对模型的学习仍有帮助。

### 6.3.2 何时需要大量 SFT 数据

- **格式简单、知识需求低的任务**（如写邮件、简单问答）：1000-5000 条高质量数据足够
- **复杂推理、领域知识密集的任务**（如数学、代码审查）：需要更多数据来"教导"推理过程
- **多轮对话**：需要更多数据来覆盖对话分支和上下文管理
- **低资源语言**：SFT 数据在一定程度上可以"教"模型处理低资源语言的指令

---

## 6.4 Loss 设计

### 6.4.1 Answer-Only Loss

SFT 中，通常只对**回答部分**计算损失，对指令/系统提示部分 mask 掉梯度：

```
Input:  <|user|>\n请解释什么是注意力机制<|assistant|>\n
Labels: [IGNORE] ... [IGNORE] 注意力机制是一种...
Loss:   只计算"注意力机制是一种..."部分
```

实现方式：将指令部分的 label 设为 `-100`（PyTorch 的 CrossEntropyLoss 默认忽略 `-100`）。

### 6.4.2 全序列 Loss vs Answer-Only

| 方案 | 优点 | 缺点 |
|------|------|------|
| **Answer-Only**（推荐） | 只优化回答质量，不浪费梯度在固定指令上 | — |
| **全序列 Loss** | 训练更稳定（更多梯度信号） | 模型会学习"记住指令"而非"理解指令" |

### 6.4.3 多轮对话的 Loss Masking

在多轮对话中，每一轮只需要对 Assistant 的回答部分计算 loss：

```
Turn 1: [User] 你好 → [IGNORE]
         [Assistant] 你好！请问有什么可以帮你的？ → [COMPUTE LOSS]
Turn 2: [User] 请解释一下 RLHF → [IGNORE]
         [Assistant] RLHF 是... → [COMPUTE LOSS]
```

---

## 6.5 多轮对话训练

### 6.5.1 对话格式

训练时需要将对话序列编码为单一长序列，并使用正确的 loss mask。以 ChatML 风格为例：

```
<|im_start|>system
你是一个有帮助的助手。<|im_end|>
<|im_start|>user
什么是Transformer？<|im_end|>
<|im_start|>assistant
Transformer是一种...<|im_end|>
<|im_start|>user
它的核心创新是什么？<|im_end|>
<|im_start|>assistant
它的核心创新是...<|im_end|>
```

### 6.5.2 角色区分与 Loss Masking 策略

| token | loss mask |
|-------|-----------|
| `<|im_start|>` + role token | IGNORE |
| User/System 消息内容 | IGNORE |
| Assistant 消息内容 | **COMPUTE** |
| `<|im_end|>` | IGNORE |

### 6.5.3 多轮训练的关键技巧

- **对话长度分布**：控制长短对话的比例（太长会撑爆 batch，太短学不到上下文管理）
- **截断策略**：从对话中间截断 vs 从结尾截断（推荐从结尾保留最近的 N 轮）
- **系统提示变化**：使用不同的 system prompt 增强泛化性

---

## 6.6 SFT 的常见问题

### 6.6.1 过拟合

SFT 数据量通常远小于预训练数据（万级 vs 万亿级），模型很容易过拟合：

- **现象**：训练 loss 很低，但生成时重复特定短语或模式
- **诊断**：监控训练集和验证集的 loss 差异；观察生成样本的多样性
- **缓解**：
  - 减少训练 epoch（1-3 个 epoch 通常足够）
  - 增加 dropout（如果模型支持）
  - 使用权重衰减
  - 数据增强（指令重述）

### 6.6.2 帮助性与安全性的平衡

SFT 数据中包含"拒绝回答"的样本会降低模型的帮助性（模型可能过度拒绝）；而完全不包含拒绝样本则不安全。

**最佳实践**：SFT 中包含约 5-10% 的拒绝样本（"对不起，我无法回答这个问题"），覆盖各类敏感话题。

### 6.6.3 输出坍缩

模型倾向于生成短而简单的回答，尤其在训练中后期。缓解方法：
- 在 SFT 数据中混入需要长回答的数据
- 在 loss 中不对过短的生成特别"奖励"

### 6.6.4 MoE 微调中的路由破坏问题 🔥

这是 MoE 模型 SFT 中的特殊问题。

**表现**：
- SFT 后，**MoE 的路由分布发生显著漂移**——预训练阶段形成的 expert specialization 被破坏
- 原本特化于"代码"的专家在 SFT 后也开始处理"常识问答"
- 路由倾向于坍缩到少数专家，失去稀疏激活的优势

**原因分析**：

1. **SFT 数据的分布偏差**：SFT 数据的任务分布与预训练数据差异较大。预训练中 50% 是网页文本，SFT 中可能 80% 是指令问答——路由被迫重新适应
2. **梯度信号竞争**：路由器的梯度来自所有训练样本，SFT 时大量同类任务的数据冲击路由器，导致路由权重朝向"万能"方向调整
3. **LR 不一致**：如果路由器的学习率与模型主体相同，router 的更新幅度可能过大

**缓解策略**：

| 策略 | 做法 | 效果 |
|------|------|------|
| **Router LR 衰减** | Router 的学习率设为主模型的 1/10 ~ 1/100 | ⭐ 最常用、最有效 |
| **固定 Router** | SFT 阶段完全冻结路由权重 | ⭐ 强约束，但可能限制新任务适配 |
| **路由蒸馏** | 用预训练模型的路由分布蒸馏 SFT 模型的路由 | 效果好但实现复杂 |
| **SFT 数据多样性** | 人工混入与预训练分布相似的数据 | 工程实践层面有效 |
| **分阶段微调** | 先在小规模质量数据上微调专家参数（冻结路由），再开放全参数 | 适合迁移学习场景 |

（参考："Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers" [2510.11370]，该论文虽然针对 RL，其路由分析同样适用于 SFT 场景）

---

## 6.7 SFT 后评测

### 6.7.1 主要评测基准

| 基准 | 评估维度 | 形式 | 说明 |
|------|---------|------|------|
| **MT-Bench** | 多轮对话质量 | GPT-4 打分（1-10） | 8 个类别 × 2 轮对话 |
| **AlpacaEval 2.0** | 单轮指令跟随 | GPT-4 胜率对比 | 805 条 prompt |
| **Arena-Hard** | 困难用户偏好 | 投票对比 | 500 条困难 prompt |
| **Open LLM Leaderboard** | 综合能力 | 多组 benchmark 平均 | 代码/推理/知识等 |

### 6.7.2 SFT 特有的评估维度

除了通用 benchmark，SFT 后应特别关注：
- **格式一致性**：是否总以正确格式开始回答
- **拒绝率**：是否合理拒绝不当请求（非过度拒绝）
- **多轮一致性**：在对话中是否能维持角色和上下文
- **幻觉率**：是否生成看似合理但子虚乌有的信息

---

## 参考来源

- [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206) — Zhou et al., NeurIPS 2023. [Used for: §6.2.3, §6.3.1]
- [Alpaca: A Strong, Replicable Instruction-Following Model](https://crfm.stanford.edu/2023/03/13/alpaca.html) — Taori et al., 2023. [Used for: §6.2.1]
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) — Ouyang et al., NeurIPS 2022 (InstructGPT). [Used for: §6.1, §6.4]
- [The Best Instruction-Tuning Data are Those That Fit](https://arxiv.org/abs/2502.04194) — 2025. [Used for: §6.2.4]
- [Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370) — 2025. [Used for: §6.6.4]
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) — Zheng et al., NeurIPS 2023. [Used for: §6.7.1]
- [LLaMA 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288) — Touvron et al., 2023. [Used for: §6.2.2]
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — DeepSeek-AI, 2024. [Used for: §6.6.4]
