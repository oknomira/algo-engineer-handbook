# 03 预训练（Pretrain）

> 从原始文本到基座大模型：数据工程、训练策略与 MoE 预训练的特殊考量。

---

## 3.1 预训练目标

大语言模型预训练的终极目标是**从海量无标注文本中学习通用的语言表示和世界知识**。核心损失函数是 **Next Token Prediction（NTP）**：

$$\mathcal{L}_{\text{NTP}} = -\frac{1}{N} \sum_{i=1}^N \log P(x_i | x_{\lt i})$$

其中 $x_i$ 是序列中的第 $i$ 个 token，$x_{\lt i}$ 是其之前的所有 token。

### 困惑度与模型能力

**困惑度（Perplexity, PPL）** 是最常用的预训练评估指标：

$$\text{PPL} = \exp\left(-\frac{1}{N} \sum_{i=1}^N \log P(x_i | x_{\lt i})\right) = \exp(\mathcal{L}_{\text{NTP}})$$

关于 PPL 与下游任务能力的关系：
- 整体趋势正相关：PPL 越低，模型通常越强
- 但存在边界递减效应：PPL 从 10 降到 8 的提升远大于从 4 降到 3.5
- PPL 无法完全反映指令跟随、推理等能力——需要后续 SFT 和 RL 释放

---

## 3.2 数据工程

数据是预训练的基石。数据的质量和配比直接决定了模型的能力上限。

### 3.2.1 数据来源

LLM 预训练数据的主要来源：

| 来源 | 代表数据集 | 规模 | 特点 |
|------|-----------|------|------|
| **网页抓取** | CommonCrawl | PB 级 | 最基础来源，噪声大 |
| **图书** | BooksCorpus, Gutenberg | TB 级 | 高质量长文本，叙事连贯 |
| **学术论文** | ArXiv, S2ORC | 百 GB | 结构化的科学知识 |
| **代码** | GitHub (The Stack) | TB 级 | 对推理和工程能力至关重要 |
| **百科** | Wikipedia | 十 GB | 高质量、多语言、结构化 |
| **社交媒体** | Reddit, X | TB 级 | 对话风格、多样性好，但噪声大 |

### 3.2.2 数据清洗流水线

典型的数据清洗流程（以 LLaMA 和 Qwen 的实践为参考）：

```
原始数据 → 语言过滤 → 质量过滤 → 去重 → PII 过滤 → 分词器评估 → 合格数据
```

**质量过滤方法**：

| 方法 | 说明 | 效果 |
|------|------|------|
| **基于启发式规则** | 长度、符号比、重复率、困惑度阈值 | 简单有效，去除明显噪声 |
| **基于分类器** | 训练 fastText/BERT 分类器区分高质量/低质量文本 | 更精细，LLaMA、Qwen 使用 |
| **基于模型评分** | 用已有 LLM 评估文本质量（如 ChatGPT 打分） | 最精确，但成本高 |

**去重（Deduplication）**：

- **精确去重**：MD5/SHA 哈希去重
- **模糊去重**：MinHash + LSH（Locality-Sensitive Hashing），对 13-gram 进行 Jaccard 相似度计算
- **URL 去重**：跨数据集移除相同 URL 来源的内容

> 去重的重要性被严重低估。研究表明，数据中存在大量重复会直接导致模型记忆能力异常下降（如逐字背诵训练数据），并降低泛化性能。

**PII（个人身份信息）过滤**：移除电子邮件、电话号码、信用卡号等敏感信息。可使用正则匹配 + NER 模型组合。

### 3.2.3 数据质量评估

在开始大规模预训练之前，应该在小规模上验证数据质量：

1. **PPL 对比**：候选数据训练的模型 PPL vs 已知高质量数据训练的 PPL
2. **人工样本检查**：随机抽样 100-1000 条人工打分
3. **下流任务评估**：在几个标准 benchmark 上对比不同数据配方的效果

（参考：Touvron et al., 2023, "LLaMA: Open and Efficient Foundation Language Models" [2302.13971]）

---

## 3.3 数据配比

给不同来源的数据分配多少比例，是预训练最重要的决策之一。

### 3.3.1 Scaling Laws

**Kaplan Scaling Laws**（Kaplan et al., 2020）：模型性能主要受参数量 $N$、数据量 $D$、计算量 $C$ 三者约束，且存在幂律关系：

$$L(N, D) \propto N^{-\alpha} + D^{-\beta}$$

- 增加模型参数量比增加数据量更有效（早期结论）
- 但该结论被后续研究修正

**Chinchilla Scaling Laws**（Hoffmann et al., 2022）：给定计算预算，模型参数量和数据量**应该等比例扩展**：

$$C_{\text{opt}} \approx 6 \times N \times D$$

即对于 $N$ 参数的模型，最优训练 token 数约为 $D = 20N$（20 tokens per parameter）。这一发现促成了"小模型 + 更多数据"的趋势。

| 模型 | 参数量 | 训练 tokens | tokens/参数比 |
|------|--------|------------|:-------------:|
| GPT-3 | 175B | 300B | ~1.7× |
| LLaMA 1 65B | 65B | 1.4T | ~22× |
| LLaMA 3 8B | 8B | 15T | ~1875× |
| DeepSeek-V3 | 671B (37B active) | 14.8T | ~22× (active) |

> 现代模型显著超出 Chinchilla 最优比——说明更多数据即使边际收益递减，仍然能带来可感知的能力提升，尤其在推理和长尾知识上。

### 3.3.2 数据混合的最优配比

如何确定不同来源数据的比例？简单按可用数据量比例混合（如 CommonCrawl 占 80%）通常不是最优。

**数据重加权方法**：

| 方法 | 核心思想 | 代表工作 |
|------|---------|---------|
| **启发式配比** | 根据经验手动调整（代码 15%、百科 5% 等） | LLaMA, GPT-3 |
| **DoReMi** | 用代理模型训练学习最优领域权重 | Xie et al., 2023 |
| **Scaling Laws for Data Mixtures** | 从理论上推导最优混合比例的 Scaling Laws | Apple, 2025 |

**LLaMA 系列公开的数据配比经验**：

| 来源 | LLaMA 1 | LLaMA 2 | LLaMA 3 |
|------|---------|---------|---------|
| 网页 | ~67% | ~65% | ~50% |
| 图书 | ~15% | ~10% | ~12% |
| 代码 | ~4.5% | ~10% | ~25%+ |
| 学术 | ~4.5% | ~8% | ~8% |
| 百科 | ~4.5% | ~4% | ~3% |

> 趋势：代码比例持续增加（因对推理能力的贡献被确认），网页比例下降（因质量筛选更严格）。

---

## 3.4 分词器

分词器（Tokenizer）将原始文本映射为模型可处理的 token 序列。

### 3.4.1 BPE（Byte-Pair Encoding）

BPE 是当前最广泛使用的分词算法（GPT、LLaMA、Qwen 均使用）：

1. 将每个字节作为一个初始 token
2. 统计所有相邻 token 对的频率
3. 合并频率最高的 token 对为新 token
4. 重复直到达到目标词表大小

**变体**：
- **BBPE（Byte-level BPE）**：GPT-2 引入，以字节为最小单位，保证任意输入都可编码。LLaMA 3 使用。
- **Unigram**：通过概率模型选择最优分词方案（SentencePiece 支持）。Qwen 使用。

### 3.4.2 词表大小选择

| 词表大小 | 代表模型 | 特点 |
|---------|---------|------|
| 32K | GPT-2, LLaMA 1 | 较早的标准 |
| 50K-100K | LLaMA 2/3, Mistral | 覆盖更多的中文字符和代码 token |
| 128K | Qwen 2.5, DeepSeek | 长 token 序列场景更高效 |
| 256K | DeepSeek-V3 | 极致长序列优化 |

**中英文混合分词的挑战**：
- 中文单字在 BPE 中对应 2-4 个 byte token，编码效率低
- 常用词（如"的"、"是"）在中文语料中出现频率极高，可能占据大量词表
- 混合语料中英文字符和空格逻辑与中文不同

### 3.4.3 分词器评估

选择分词器时关注的指标：
1. **压缩率**（compression ratio）：token 数 / UTF-8 byte 数，越高越好
2. **OOV（Out-of-Vocabulary）率**：越低越好
3. **下游任务 PPL**：在固定模型架构下对比不同分词器的效果

（参考：Sennrich et al., 2016, "Neural Machine Translation of Rare Words with Subword Units"）

---

## 3.5 超参配置

### 3.5.1 学习率调度

现代 LLM 预训练普遍使用 **Cosine Decay with Warmup**：

$$\text{LR}(t) = \begin{cases}
\eta_{\text{min}} + \frac{t}{T_{\text{warmup}}} \cdot (\eta_{\text{max}} - \eta_{\text{min}}) & t < T_{\text{warmup}} \\
\eta_{\text{min}} + \frac{1}{2}(\eta_{\text{max}} - \eta_{\text{min}})\left(1 + \cos\left(\frac{t - T_{\text{warmup}}}{T_{\text{total}} - T_{\text{warmup}}} \pi\right)\right) & t \geq T_{\text{warmup}}
\end{cases}$$

**典型参数**：

| 参数 | 典型值 | 说明 |
|------|--------|------|
| $\eta_{\text{max}}$ | 1e-4 ~ 3e-4 | 最大学习率，模型越大通常越小 |
| $\eta_{\text{min}}$ | $\eta_{\text{max}} / 10$ | 终止学习率 |
| $T_{\text{warmup}}$ | 2000 ~ 5000 steps | 预热步数 |
| **Batch size** | 1M ~ 4M tokens | 随模型增大而增大 |
| **Gradient clipping** | 1.0 | 防止梯度爆炸 |

### 3.5.2 权重初始化

初始化的选择对深层训练稳定性有显著影响：

| 方法 | 适用场景 | 说明 |
|------|---------|------|
| **Xavier/Glorot** | 标准 Transformer | 基于输入/输出维度均匀初始化 |
| **Kaiming/He** | 使用 ReLU 的模型 | 考虑 ReLU 的非线性特性 |
| **DeepNet Init** | 超深层模型（100+ 层） | 放大残差初始化值，防止激活消失 |
| **Small Init** | 预训练已稳定的大模型 | 最后一层输出投影初始化为很小的值 |

### 3.5.3 优化器选择 🔥

现代 LLM 预训练中，优化器的选择直接影响训练稳定性和收敛速度。

#### AdamW：当前主流

AdamW（Loshchilov & Hutter, 2019）是几乎所有主流模型（LLaMA、Qwen、DeepSeek、MiMo）的默认优化器：

$$\theta_{t+1} = \theta_t - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} - \eta \lambda \theta_t$$

关键参数：$\beta_1 = 0.9$, $\beta_2 = 0.95$（LLaMA 标准），weight decay $\lambda = 0.1$。

#### Muon：新一代动量优化器 🔥

Muon（MomentUm Orthogonalized by Newton-schulz）是 2025 年引起广泛关注的新优化器，已被 GLM-5 和 Kimi-K2 采用。核心创新：对梯度矩阵施加 **Newton-Schulz 正交化**，使梯度更新在矩阵层面上保持更好的方向一致性。

| 特性 | AdamW | Muon |
|------|-------|------|
| 梯度处理 | 逐元素缩放（element-wise） | 矩阵级正交化（matrix-wise） |
| 内存占用 | 2× 参数量（m, v） | 1× 参数量（仅 momentum） |
| 大 batch 稳定性 | 需要调 $\beta_2$ | 天然更稳定 |
| 代表模型 | LLaMA, Qwen, DeepSeek | GLM-5, Kimi-K2 |
| 超参数敏感度 | 中等 | 较低 |

**Muon 的核心思想**：

```
标准 SGD with Momentum:
  B_t = μ·B_{t-1} + g_t
  θ_t = θ_{t-1} - η·B_t

Muon (正交化 momentum):
  B_t = μ·B_{t-1} + g_t
  O_t = NewtonSchulz(B_t)   ← 将更新矩阵正交化
  θ_t = θ_{t-1} - η·O_t
```

Newton-Schulz 迭代将梯度矩阵投影到正交矩阵空间，保证每次更新在矩阵的各个方向上等距传播，避免了 Adam 在深层网络中常见的梯度方向漂移问题。

> **实践观察**：GLM-5 从 AdamW 切换到 Muon 后，配合参数量翻倍，模型效果有显著提升。这表明优化器的改进可能与模型规模扩展产生协同效应。

| 优化器 | 适用场景 | 代表使用者 |
|--------|---------|-----------|
| **AdamW** | 通用首选，成熟稳定 | LLaMA, Qwen, DeepSeek-V3, MiMo |
| **Muon** | 大模型预训练，追求极致性能 | GLM-5, Kimi-K2 |
| **MuonClip** | Muon + 梯度裁剪变体 | Kimi-K2 |
| **Lion** | 内存受限场景 | 部分学术实验 |

---

## 3.6 预训练的稳定性

大规模预训练中，训练崩溃是最令人头疼的问题。

### 3.6.1 Loss Spikes

损失值突然飙升是预训练中最常见的异常：

**常见原因**：
1. **数据异常**：批次中包含异常数据（如畸形的 base64 编码文本）
2. **学习率过高**：Cosine 衰减过程中出现了突兀的 batch
3. **混合精度问题**：FP16 训练中的梯度溢出
4. **MoE 路由崩塌**：MoE 模型所有 token 涌入同一专家

**诊断方法**：
- 观察 spike 前后的梯度 norm 变化
- 检查 spike 所在 batch 中数据的 logits 分布
- MoE 模型重点关注各专家的 token 分配比例

### 3.6.2 恢复策略

| 策略 | 适用场景 | 做法 |
|------|---------|------|
| **跳过异常 batch** | 数据问题 | 回退到 spike 前的 checkpoint，跳过异常 batch |
| **梯度裁剪** | 常规预防 | 将梯度 norm 限制在 max_norm 以内（通常 1.0） |
| **Loss Scaling** | 混合精度训练 | 动态调整 loss scaling 因子 |
| **降低 LR** | 训练后期不稳定 | 暂时降低学习率，稳定后再恢复 |
| **增加 warmup** | 启动不稳定 | 延长学习率预热阶段 |

### 3.6.3 监控最佳实践

训练中至少需要实时监控以下指标：

- **Loss**：确认平稳下降
- **Gradient Norm**：不应突然增大 10× 以上
- **Perplexity**：验证集 PPL 实时跟踪
- **MoE 负载均衡**：每个专家的 token 分配比例（方差应较小）
- **Token 处理吞吐**：TGS（Tokens per Second per GPU）

---

## 3.7 MoE 预训练的特殊考量 🔥

MoE 模型的预训练与密集模型有显著不同，涉及路由负载均衡、专家容量、训练稳定性等一系列特殊问题。

### 3.7.1 路由负载均衡

MoE 的核心挑战：如何防止所有 token 涌入少数"万能"专家？

**Auxiliary Loss（传统方法）**：

最经典的方案是在总损失中添加辅助损失，惩罚路由不均衡。DeepSeekMoE 使用两种：

$$\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^N f_i \cdot P_i$$

其中 $f_i$ 是分配给第 $i$ 个专家的 token 比例，$P_i$ 是 Router 对第 $i$ 个专家的平均门控概率。

**Auxiliary-Loss-Free（DeepSeek-V2 创新）**：

DeepSeek-AI (2024) 在 [2408.15664] 中发现：辅助损失虽然能实现负载均衡，但会引入**干扰梯度**，损害模型性能。

替代方案：**Loss-Free Balancing**——不添加辅助损失，而是在路由决策前动态调整每个专家的偏置项（bias）：

$$g_i = \text{TopK}(\text{softmax}(x \cdot W_g + b_i), k)$$

其中 $b_i$ 根据每个专家历史接收 token 数量动态调整：
- 专家接收太多 token → 降低其 bias
- 专家接收太少 token → 提高其 bias

这种方式**不产生梯度**，因此不会干扰模型的主要学习目标。

**Router Z-Loss**：

另一种数值稳定性技术，在损失中加入 Z-Loss 防止 Router 的 logits 值过大：

$$\mathcal{L}_Z = \frac{1}{N} \sum_{i=1}^N \left(\log \sum_{j=1}^E \exp(g_{ij})\right)^2$$

Z-Loss 的核心作用是**稳定 Router 的数值范围**，避免极端 logits 导致 softmax 饱和。

（参考：DeepSeek-AI, 2024, "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts" [2408.15664]）

### 3.7.2 专家容量与 Token Dropping

**Capacity Factor（容量因子）** 控制每个专家可以处理的 token 数量上限：

$$\text{Expert Capacity} = \text{Capacity Factor} \times \frac{\text{Tokens Per Batch}}{\text{Number of Experts}}$$

| Capacity Factor | 效果 |
|:---------------:|------|
| 1.0 | 严格平均分配，部分 token 可能被丢弃（dropped）|
| 1.25 | 常规设置，允许一定弹性 |
| 2.0 | 高弹性，但计算浪费较多 |

**Token Dropping**：当分配给某专家的 token 超过其 capacity 时，超出的 token 不会被处理（梯度直接跳过）。这是一个有争议的做法——被丢弃的 token 完全失去了学习机会。

### 3.7.3 MoE Scaling Laws

MoE 的 Scaling Laws 与密集模型不同，因为总参数量和激活参数量是**解耦**的：

- **激活参数**决定了推理计算量
- **总参数**决定了模型承载知识的上限

经验结论：
- 固定激活参数量，增加专家数量（总参数量）通常能提升模型质量
- 但边际收益递减：从 8 专家到 64 专家的提升 > 从 64 专家到 256 专家
- 细粒度专家（fine-grained experts）在同等总参数量下表现优于粗粒度专家

### 3.7.4 MoE 训练稳定性

**路由震荡**：MoE 训练早期路由选择可能剧烈波动，一个 batch 选专家 A，下一个 batch 选专家 B。这导致：
- 每个专家接收到的训练信号不稳定
- 模型收敛变慢

**缓解方法**：
- 延长预热阶段
- Router 的 LR 设置小于主模型（约 1/10）
- 使用 Router Z-Loss 稳定 logits

### 3.7.5 Continue Pretrain 与 MoE

**增加新专家**：当 MoE 模型需要学习新领域知识时，可以添加新的专家并保持已有专家冻结。这可以避免灾难性遗忘，同时注入新能力。

**Domain Adaptive Pretrain 的热启动**：
- 使用原始模型的路由权重初始化新领域数据的路由
- 或者在第一阶段固定路由器，只训练专家
- 第二阶段再开放所有参数

（参考：Cameron R. Wolfe, "Mixture-of-Experts (MoE) LLMs"）

---

## 3.8 课程学习与阶段训练

### 3.8.1 从短序列到长序列

现代 LLM 通常在两个阶段中增加上下文长度：

- **第一阶段**（大部分训练）：2K-8K tokens
- **第二阶段**（阶段训练）：8K-128K tokens，配合 RoPE 基频调整

### 3.8.2 从粗数据到精数据

部分工作（如 Qwen 的实践）使用多阶段数据策略：

- **早期**：大量网页数据，快速建立广泛知识
- **中期**：增加图书和学术论文比例，深化知识
- **后期**：增加代码和高质量指令数据，为 SFT 准备

---

## 3.9 显存估算

预训练中的显存规划直接影响能否训练成功。以下是核心估算公式。

### 3.9.1 模型参数显存

$$
\text{Param Memory} = N \times \text{bytes per param}
$$

| 精度 | bytes/param | 7B 模型 | 70B 模型 |
|:----:|:-----------:|:-------:|:--------:|
| FP32 | 4 | 28 GB | 280 GB |
| FP16/BF16 | 2 | 14 GB | 140 GB |
| INT8 | 1 | 7 GB | 70 GB |

### 3.9.2 优化器状态（AdamW）

$$
\text{Optimizer Memory} = N \times \text{bytes per param} \times \text{states per param}
$$

| 优化器 | states/param | 单 state 精度 | 7B (BF16) | 70B (BF16) |
|:-----:|:-----------:|:------------:|:---------:|:----------:|
| SGD | 1 | 同参数 | - | - |
| AdamW (FP32) | 3 | 4 bytes | 84 GB | 840 GB |
| AdamW (混合) | 2 mom FP32 + 1 param BF16 | 4+4+2 | 70 GB | 700 GB |

### 3.9.3 梯度

$$
\text{Gradient Memory} = N \times \text{bytes per grad}
$$

通常梯度用与参数相同精度存储（BF16 训练时梯度为 BF16）。

### 3.9.4 激活值（Activation Memory）

这是最容易被低估的部分。Transformer 层的激活值取决于 **batch size、序列长度、隐藏维度、层数**：

$$
M_{\text{act}} \approx L \times B \times s \times d \times (34 + 5 \times \frac{A}{d}) \times \text{bytes}
$$

其中 $L$ 是层数，$B$ 是 batch size（micro-batch），$s$ 是序列长度，$d$ 是隐藏维度，$A$ 是 attention heads 数。

对于 7B 模型（$L=32, d=4096, A=32$）、单 micro-batch（$B=1$）、$s=4096$、BF16（2 bytes）：

$$
M_{\text{act}} \approx 32 \times 1 \times 4096 \times 4096 \times (34 + 5 \times \frac{32}{4096}) \times 2 \approx 32 \times 4096 \times 4096 \times 34 \times 2 \approx \textbf{36 GB}
$$

激活显存可以**很大**——比模型参数本身还大。这就是 Gradient Checkpointing（Activation Recomputation）的意义：用额外 33% 的计算换取激活值从 36 GB 降到约 $2 \times \sqrt{B}$ 比例。

### 3.9.5 总显存速算公式

$$
\text{Total Memory} = \underbrace{N \times (p_{\text{param}} + p_{\text{grad}})}_{\text{参数+梯度}} + \underbrace{N \times p_{\text{opt}} \times s_{\text{opt}}}_{\text{优化器状态}} + \underbrace{M_{\text{act}}}_{\text{激活值}} + \underbrace{M_{\text{comm}}}_{\text{通信缓冲}}
$$

**工程速算**：BF16 训练下，总显存 ≈ 参数量的 **16-20 倍**（假设未启用 Gradient Checkpointing）。例如 7B 模型约需 112-140 GB。

**启用 Activation Recomputation 后**：总显存 ≈ 参数量的 **6-8 倍**。7B 约 42-56 GB——这就是为什么 A100-80GB × 2 可以训 7B，而单卡 A100-80GB 只能训 7B（激活值必须用 Recomputation）。

---

## 参考来源

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — Kaplan et al., 2020. [Used for: §3.3.1]
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) — Hoffmann et al., NeurIPS 2022 (Chinchilla). [Used for: §3.3.1]
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) — Touvron et al., 2023. [Used for: §3.2.2, §3.3.2]
- [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) — DeepSeek-AI, 2024. [Used for: §3.7.1]
- [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066) — DeepSeek-AI, ACL 2024. [Used for: §3.7.1]
- [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://arxiv.org/abs/2205.09236) — Xie et al., NeurIPS 2023. [Used for: §3.3.2]
- [Scaling Laws for Optimal Data Mixtures](https://machinelearning.apple.com/research/optimal-data-mixtures) — Apple, 2025. [Used for: §3.3.2]
- [Bloom: A 176B-Parameter Open-Access Multilingual Language Model](https://arxiv.org/abs/2211.05100) — Workshop et al., 2022. [Used for: §3.2.2]
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — DeepSeek-AI, 2024. [Used for: §3.7.3, §3.7.4]
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — Sennrich et al., ACL 2016. [Used for: §3.4]
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) — Bai et al., 2024. [Used for: §3.8.2]
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) — Korthikanti et al., MLSys 2023. [Used for: §3.9.4]
- [Efficient Large-Scale Language Model Training on GPU Clusters](https://arxiv.org/abs/2104.04473) — Narayanan et al., SC 2021. [Used for: §3.9.5]
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — Rajbhandari et al., SC 2020. [Used for: §3.9.5]
