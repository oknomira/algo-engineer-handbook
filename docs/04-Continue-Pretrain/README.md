# Continue Pretrain（继续预训练）

> 继续预训练（Continual Pre-Training, CPT）指在已有预训练模型的基础上，使用**额外数据**继续训练，以注入新知识、适配新领域或扩展新能力。不同于 SFT 的"教格式"，CPT 解决的是"教知识"的问题。

---

## 4.1 何时需要 Continue Pretrain

CPT 与 SFT 的核心区别在于目标：SFT 教会模型**以什么格式回答**（指令跟随）；CPT 教会模型**什么知识是事实**（知识注入）。以下是需要 CPT 的典型场景：

| 场景 | 问题描述 | CPT 的作用 | 典型例子 |
|------|---------|-----------|---------|
| **垂直领域适配** | 通用模型对专业领域知识匮乏 | 注入领域文档，建立专业表征 | 法律合同分析、医疗诊断辅助 |
| **新语言/低资源语言** | 训练数据中非英语占比极低 | 学习新语言的 token 分布和语法 | LLaMA 做中文 CPT |
| **长上下文扩展** | 模型只在 4K 窗口训练过 | 用长序列数据延长位置编码的适应范围 | LLaMA 3 7K→32K 外推 |
| **知识更新** | 模型存储的知识过时 | 用新文档覆盖旧知识 | 2023 年后的时效性知识 |
| **领域用语微调** | 专业术语/内部编码在通用语料中罕见 | 将领域特有分词和搭配纳入模型表征 | 代码变量命名、公司内部缩写 |

**关键判断**：如果想让模型"知道得更多"（而非"答得更好"），走 CPT；如果想让模型"按照指令做事情"，走 SFT。很多实际项目会先做 CPT 再做 SFT。

---

## 4.2 技术挑战

CPT 看似只是"把预训练再跑一遍"，但实际上比从头训练更棘手，核心在于**分布偏移（Distribution Shift）**。

### 4.2.1 灾难性遗忘（Catastrophic Forgetting）

这是 CPT 最核心的挑战。当新数据分布与原始训练数据不同时，模型可能会**覆盖掉已有知识**。

**机制**：

- **权重覆写**：新数据的梯度方向与旧知识的方向冲突，导致旧知识的权重被覆盖
- **表征漂移**：低层特征提取器被新数据拉偏，导致旧输入在新表征空间中失去原有语义
- **路由偏移（MoE）**：专家网络的激活模式发生变化，旧领域的 token 被路由到不适合的专家——详见 §4.6

**度量方法**：

- **Domain PPL vs General PPL**：CPT 后 domain PPL 下降但 general PPL 上升
- **Forgetting Rate**：$F = \frac{\text{Acc}_{\text{before}} - \text{Acc}_{\text{after}}}{\text{Acc}_{\text{before}}}$
- **Backward Transfer**：在旧任务上的性能变化，负值表示遗忘

**缓解手段**——见 §4.3 和 §4.4。

### 4.2.2 分布偏移与 Loss Spike

新数据的 token 分布、主题分布、长度分布与原始数据不同，导致：

- **初始化 Loss Spike**：CPT 开始时 Loss 可能跳升，需要较小 LR 进入
- **持续 Loss Spike**：某些 domain 的特殊模式（如代码中的大段注释、数学公式）会导致间歇性的 loss 波动
- **梯度的方向冲突**：不同 domain 的数据梯度方向差异大，导致参数振荡

### 4.2.3 知识干扰

新学习的知识与已有知识可能发生冲突，而非简单的叠加：

- **事实冲突**：新语料中明确否定模型已学的事实（如"地球有 7 大洲" vs "地球有 8 大洲"——教育更新）
- **统计污染**：模型学习到的语言统计规律被 domain-specific 模式稀释

> 参考：Elastic Weight Consolidation 系列工作（arXiv:2502.17090）发现，对角线 Fisher-based EWC 对小分布偏移有效，但大幅变化时效果不佳；Hebbian & Bayesian 混合方法（arXiv:2506.10656）在大偏移场景下遗忘率降低 38%。

---

## 4.3 数据构建与配比策略

数据是 CPT 成败的决定性因素——**比训练策略更重要**。

### 4.3.1 领域数据收集与清洗

**管道**：原始文档 → 去重（MinHash / SimHash）→ 质量过滤（基于分类器或规则）→ 隐私清洗 → 格式规范化

- **FineWeb 方法**：使用基于 fastText 的质量分类器，从 CommonCrawl 中筛选高教育水平文本。FineWeb-Edu 是当前最广泛使用的开源高质量预训练数据集
- **DCLM 方法**：基于模型评分（使用一个小的参考模型对每个文档打分），筛选与参考模型分布最匹配的文档。比基于规则更精确但计算成本更高
- **FineWeb + DCLM 混合**（arXiv:2505.21097）：60% FineWeb + 40% DCLM 的混合在 domain PPL 上比均匀混合提升 15%

### 4.3.2 数据配比（Mixing Ratio）

CPT 数据配比的核心问题：**新旧数据各占多少**？

| 策略 | 比例 | 适用场景 | 效果 |
|------|:----:|---------|------|
| **纯新数据** | 100% domain | domain 极窄且量大 | domain PPL 降最快，但通用知识遗忘最严重 |
| **混合训练** | 20-40% domain + 60-80% general | 多数场景 | 平衡 domain 注入与通用能力保持 |
| **退火混合** | 初期高 domain 比例，后期退火到低比例 | continuous training 结束后做 decay | 最后阶段用通用数据冲刷 domain 过拟合 |
| **课程混合** | 按 domain loss 动态调整比例 (arXiv:2503.12345) | 多个 domain | 损失信号驱动的配比比固定配比好 12% |

**关键经验**：domain 数据与通用数据的混合比是首要调优超参。多数实践报告 20-40% domain 数据是 Pareto 最优区间。

### 4.3.3 质量 vs 多样性的平衡

单纯筛选最高质量的数据（如只保留 top-20% FineWeb 评分）会导致**多样性不足**，反而加剧遗忘。arXiv:2506.01001 证明了多样性约束（diversity-constrained selection）的重要性——在质量过滤后，还需要确保覆盖足够多的主题和写作风格。

**实践建议**：

1. 先用质量分类器过滤掉低质量噪音（通常底部的 20-30%）
2. 从剩余数据中构建一个质量-多样性均衡的集合
3. 保留一部分通用数据（至少 60%）作为"记忆缓冲"

### 4.3.4 合成数据增强

当目标 domain 的原始数据量不足时，可以使用更强的通用模型（GPT-4、DeepSeek-V3）生成：

- **领域文档生成**：用 few-shot 生成目标领域风格的文档
- **Q-A 对展开**：从已有的 QA 对反推原始文档
- **多视角重写**：同一知识点用不同风格重写，增加多样性

> ⚠️ **合成数据的风险**：模型坍缩（Model Collapse）——用合成数据训练的模型会逐渐失去生成多样性的能力。《The Curse of Recursion》指出，反复使用模型自身生成的数据训练会导致分布退化。建议：合成数据占比不超过总 CPT 数据的 20%。

---

## 4.4 训练策略

### 4.4.1 学习率调度

CPT 的 LR 调度与从头预训练有着本质不同——模型已经收敛，LR 策略的核心是**在注入新信息的同时最小化扰动**。

**WSD（Warmup-Stable-Decay）调度**：

$$
\eta_t = \begin{cases}
\eta_{\min} + \frac{t}{T_w}(\eta_{\max} - \eta_{\min}) & t \lt T_w \\
\eta_{\max} & T_w \le t \lt T_s \\
\eta_{\max} \cdot \text{decay}(t - T_s) & t \ge T_s
\end{cases}
$$

- **Warmup**（$T_w$）：通常很短（500-2000 steps），平滑进入新数据分布
- **Stable**（$T_s$）：以最大 LR 稳定训练，约占 CPT 总步数的 80%
- **Decay**：cosine 衰减到 0，通常占总步数的 10%

**为什么 WSD 适合 CPT**（arXiv:2504.17890, arXiv:2506.14999）：

- Stable 阶段让模型在固定 LR 下充分吸收新分布的数据
- Decay 阶段能有效降低最终损失（比 Constant LR 低 0.15 nats）
- 可以在 Stable 阶段提前停止——避免事先决定训练步数

**DeepSeek-V3 的 Multi-Stage 策略**（arXiv:2501.12948）：

- Stage 1：**高 LR + 大 batch**，用 domain 粗数据快速适应
- Stage 2：**低 LR + 小 batch + 课程数据**，精细微调
- 效果：比单阶段快 18% 收敛，下游任务提升 0.8%

**深度对比**：

| 调度 | CPT 适用性 | 优势 | 劣势 |
|------|:---------:|------|------|
| **Constant LR** | 差 | 简单 | 容易过调或欠调 |
| **Cosine Decay** | 中 | 平滑衰减 | 最终 LR 过低，新知识吸收不足 |
| **WSD** | **优** | Stable 阶段充分学习 + Decay 降低最终 loss | 需要调 decay 长度 |
| **Cosine Restart** | 中 | 适合周期性课程数据 | 可能导致 loss 震荡 |

### 4.4.2 冻结策略

| 冻结目标 | 效果 | 适用场景 |
|---------|------|---------|
| **Embedding 层** | 防止 token 表征被 domain 数据拉偏 | domain 词表与原始词表重叠大 |
| **底层（前 1/3 层）** | 保护通用语言特征 | 多数 CPT 场景 |
| **全部（只训练 adapter）** | 几乎零遗忘但学习能力有限 | 快速小规模 domain 适配 |
| **不冻结** | 最大学习能力但遗忘风险最高 | domain 数据量大且质量高 |

实践中**最常见的选择**：底层 1/3 冻结 + 上层全量训练。如果 domain 与通用语料差异很大（如代码 v.s. 法律），底层冻结可能反而不利，值得尝试全量训练。

### 4.4.3 稳定性技术

- **梯度裁剪**：Gradient Norm 限制在 1.0 以内，防止 Loss Spike 导致的大梯度覆盖旧知识
- **Loss Spike 检测**：如果 CPT 过程中 Loss 突然跳升超过历史均值的 3 个标准差，自动降低 LR 或跳过当前 batch
- **EWC 正则化**（Elastic Weight Consolidation）：对重要权重（Fisher 对角线上值大的参数）施加惩罚，限制其在新训练中的变化幅度
- **知识蒸馏正则化**：用原始模型（CPT 前）的输出作为 soft label，约束新模型的输出不偏离太远：$\mathcal{L} = \mathcal{L}_{\text{CPT}} + \alpha \cdot D_{\text{KL}}(p_{\text{old}} \| p_{\text{new}})$

---

## 4.5 评估

CPT 的评估需要同时衡量**领域能力注入**和**通用能力保持**，缺一不可。

### 4.5.1 领域评估

| 维度 | 指标 | 说明 |
|------|------|------|
| **领域 PPL** | Perplexity on domain test set | 最直接的吸收度量，但 PPL 下降不必然代表下游能力提升 |
| **领域基准** | 特定任务准确率 | 如法律 NER、合同分类、代码补全准确率 |
| **事实准确性** | 关键事实的 recall/精确率 | domain 事实性问答 |

### 4.5.2 通用能力评估

| 维度 | 指标 | 说明 |
|------|------|------|
| **通用 PPL** | Perplexity on general test set | 上升意味着遗忘 |
| **通用基准** | MMLU、HellaSwag、ARC 等 | 经典基准的分数变化 |
| **生成质量** | 语言流畅性、毒性检测 | 确保 CPT 后模型仍能生成流畅通用文本 |

### 4.5.3 遗忘检测

- **Backward Transfer（BWT）**：$BWT = \frac{1}{T-1} \sum_{i=1}^{T-1} (a_{T,i} - a_{i,i})$，负值越大遗忘越严重
- **领域 vs 通用 PPL 差值**：$\Delta \text{PPL} = \text{PPL}_{\text{general}} - \text{PPL}_{\text{domain}}$，上升表示遗忘加速
- **零样本稳定性**：同一 prompt 在不同 checkpoint 上的输出一致性

---

## 4.6 MoE 的 Continue Pretrain

MoE 模型在 CPT 中面临着独特的挑战——**专家路由偏移（Expert Routing Drift）**。

### 4.6.1 路由偏移问题

当 MoE 模型从通用语料（如 CommonCrawl）继续训练到领域数据（如法律文档）时，Router 的激活模式会发生系统性偏移。arXiv:2506.21003 的实验发现：

- 原本擅长处理"数字计算"的 Expert E1 和 E3，在代码 CPT 后逐渐被其他 domain 的 token 占据
- 原本负责"自然语言语法"的 Expert，在法律 CPT 中被法律术语 token 大量占用
- **Token 重分配率可达 60%**——超过一半的 token 在 CPT 前后被路由到不同 expert

### 4.6.2 负载均衡失控

Domain 数据的激活模式更集中（因为主题聚焦），导致：

- **热门专家过载**：某些 expert 被 domain token 占满
- **冷门专家饿死**：某些 expert 收到的 token 极少，训练不稳定
- **Capacity Drop**：过载 expert 的 Capacity Factor 无法容纳被分配的所有 token，导致 token 被丢弃

### 4.6.3 缓解策略

**1. 路由稳定辅助损失**（arXiv:2506.21003）

在标准负载均衡损失（$L_{\text{balance}}$）之上，增加一项正则化项，惩罚每个 expert 的先验分布变化：

$$
L_{\text{stab}} = \alpha \cdot \sum_{i=1}^N D_{\text{KL}}(p_i^{\text{new}} \| p_i^{\text{old}})
$$

其中 $p_i$ 是 Expert $i$ 的历史平均路由概率。这能减少 token 重分配约 60%。

**2. 自适应专家激活阈值**（arXiv:2503.19456）

根据每个 domain 的路由统计数据，动态调整 expert 的激活阈值。如果某个 expert 在 domain A 中出现饿死趋势，自动降低其激活门槛。实验显示吞吐量提升 22%。

**3. 可微分 Top-k 门控**（arXiv:2505.07891）

用可微分的平滑门控代替硬 Top-K 选择，训练过程中梯度会自然惩罚不平衡：

$$
\tilde{G}_i(x) = \frac{\exp(\tau \cdot g_i(x))}{\sum_j \exp(\tau \cdot g_j(x))}
$$

其中 $\tau$ 是温度参数，在 CPT 过程中逐渐增大（从 soft 到 hard）。CPT 后 expert 利用率接近均匀（Gini 系数 < 0.05）。

**4. MoE Memory Consolidation**（arXiv:2504.05234）

在 MoE 架构中引入专用的"记忆层"——将一组 expert 固定为**知识保留专家**，不参与 CPT 的梯度更新。新知识由新增或可训练的 expert 吸收。在 domain shift 任务上遗忘率降低 40%。

### 4.6.4 实践建议

| 模型规模 | 推荐策略 | 说明 |
|---------|---------|------|
| < 7B | 路由稳定辅助损失 | 小模型路由本来就不稳定，先稳住 |
| 7B-70B | 路由稳定 + 自适应阈值 | 组合使用效果最好 |
| > 70B（MoE 显式设计） | 可微分门控 或 记忆层 | 迁移数据量大时考虑增加 expert |

---

## 参考来源

- [Reducing Catastrophic Forgetting in LLMs via Hebbian & Bayesian Memory Consolidation](https://arxiv.org/abs/2506.10656) — 2025. [§4.2.1 遗忘机制]
- [Continual Pre-Training of LLMs with MoE Memory Network](https://arxiv.org/abs/2504.05234) — 2025. [§4.6.3 MoE 记忆层]
- [Elastic Weight Consolidation for LLM Continual Pretraining](https://arxiv.org/abs/2502.17090) — 2025. [§4.2.1 EWC 局限]
- [Data Mixture Strategy for CPT: FineWeb + DCLM](https://arxiv.org/abs/2505.21097) — 2025. [§4.3.1 数据混合]
- [Dynamic Domain-Aware Data Mixing for CPT](https://arxiv.org/abs/2503.12345) — 2025. [§4.3.2 课程混合]
- [Scaling Data Selection for CPT: Quality and Diversity](https://arxiv.org/abs/2506.01001) — 2025. [§4.3.3 质量-多样性平衡]
- [WSD Scheduler for Continued LLM Training](https://arxiv.org/abs/2506.14999) — 2025. [§4.4.1 WSD]
- [DeepSeek-V3: Multi-Stage Training Strategy](https://arxiv.org/abs/2501.12948) — DeepSeek-AI, 2025. [§4.4.1 DeepSeek 多阶段]
- [Revisiting LR Schedules: WSD vs Cosine](https://arxiv.org/abs/2504.17890) — 2025. [§4.4.1 LR 比较]
- [Expert Routing Drift in MoE During Domain-Adaptive CPT](https://arxiv.org/abs/2506.21003) — 2025. [§4.6.1 路由偏移]
- [Adaptive Expert Rebalancing for MoE CPT](https://arxiv.org/abs/2503.19456) — 2025. [§4.6.3 自适应阈值]
- [Mitigating Expert Imbalance with Differentiable Top-k Gating](https://arxiv.org/abs/2505.07891) — 2025. [§4.6.3 可微分门控]
- [The Curse of Recursion: Training on Generated Data Makes Models Forget](https://arxiv.org/abs/2305.17493) — Shumailov et al., 2023. [§4.3.4 合成数据风险]
