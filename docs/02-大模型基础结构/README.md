# 02 大模型基础结构与原理

> 从 Transformer 到现代 LLM 架构的完整知识体系。

---

## 2.1 从 Transformer 到 Decoder-Only 范式

### 2.1.1 原始 Transformer

Transformer 架构由 Vaswani et al. (2017) 在 "Attention Is All You Need" 中提出，其核心由 **Encoder-Decoder** 结构组成：

- **Encoder**：由 N 层堆叠，每层包含 Multi-Head Self-Attention + Feed-Forward Network（FFN），负责将输入序列编码为连续表征
- **Decoder**：由 N 层堆叠，每层包含 Masked Self-Attention + Cross-Attention（关注 Encoder 输出）+ FFN，用于自回归生成

原始 Transformer 针对机器翻译任务设计，Encoder 读取完整输入序列，Decoder 逐 token 生成。

### 2.1.2 为什么 LLM 全面转向 Decoder-Only？

GPT 系列（Radford et al., 2018; Brown et al., 2020）率先证明 **Decoder-Only** 架构在大规模语言建模中的有效性。随后 LLaMA（Touvron et al., 2023）、Qwen（Bai et al., 2023）、DeepSeek 等主流模型也全面采用 Decoder-Only 设计。核心原因：

| 因素 | 说明 |
|------|------|
| **扩展性** | Decoder-Only 每层结构相同，计算模式统一，更容易在大规模集群上高效并行 |
| **任务统一** | 所有 NLP 任务（生成、分类、抽取）统一为 next token prediction，无需任务特定结构 |
| **推理效率** | 去除了 Cross-Attention，KV Cache 只需缓存 Self-Attention 的结果，显存占用更低 |
| **架构简洁** | 无 Encoder-Decoder 的信息不对称，训练和推理的代码路径高度一致 |

### 2.1.3 现代 Decoder-Only 架构总览

现代 LLM 的 Decoder-Only 架构可抽象为以下组件链：

```
                         Decoder-Only 整体流水线
┌──────────────┐    ┌───────────┐    ┌─────────────────┐    ┌─────────┐    ┌───────────────┐
│ Input Tokens │───▶│ Embedding │───▶│ Decoder Layer   │───▶│ LM Head │───▶│ Output Logits │
└──────────────┘    └───────────┘    │     × N         │    └─────────┘    └───────────────┘
                                     └────────┬────────┘
                                              │
                    ┌─────────────────────────┘
                    ▼
         Decoder Layer 内部结构 (× N 层)
┌──────────────────────────────────────────────────────────────────┐
│                                                                    │
│  Input ──▶ [Attention Block] ──▶ [Norm] ──▶ [Add]                 │
│                Self-Attention                                      │
│              + Position Enc                                        │
│                                                                    │
│              ──▶ [FFN Block] ──▶ [Norm] ──▶ [Add] ──▶ Output      │
│               SwiGLU / Gated                                      │
│                                                                    │
└──────────────────────────────────────────────────────────────────┘
```

**关键设计要素**（本章逐节展开）：
1. Attention 机制的类型与变体
2. 位置编码方案
3. 前馈网络与激活函数选择
4. 归一化与残差连接设计
5. 可选的 Mixture-of-Experts 扩展

---

### 2.1.4 Engram：N-gram 增强 Transformer 🔥

> 将统计 N-gram 语言模型的思想注入 Transformer，用极低成本获得显著的预训练收益。

**动机**：Transformer 的注意力机制擅长捕捉长程依赖，但对局部短语搭配（collocation）的建模效率不及传统的 N-gram 语言模型。Engram（N-gram Enhanced Transformer）通过在 Embedding 层注入 N-gram 特征来解决这一 gap。

**核心架构**：

```
Input Tokens → Vocab Embedding → Transformer Block (× N)
                    │                    │
                    │            ┌───────┴────────┐
                    │            │  Attention/MoE  │
                    │            │       +         │
                    │            │    Engram        │
                    │            └────────────────┘
                    │
            ┌───────┴────────┐
            │  Engram Module  │
            │                 │
            │  2-Gram Embed ──┤
            │       │         │
            │     Hash ───────┤
            │                  ├── Concat → Linear → Scaled Dot → Conv → +
            │  3-Gram Embed ──┤
            │       │         │
            │     Hash ───────┘
            └────────────────┘
```

Engram 模块在 Embedding 层添加两条并行路径：
1. **2-Gram Embedding**：相邻两个 token 的特征，通过哈希映射到固定维度
2. **3-Gram Embedding**：相邻三个 token 的特征
然后 Concat → Linear 变换 → Scaled Dot Product → 卷积融合，叠加到主路 Input Hidden。

**与 MoE 的协同：U 形扩展定律**

在 Engram × MoE 的联合架构中，存在一个"U 形"最优区间：纯 Engram（$\\rho=0\\%$）和纯 MoE（$\\rho=100\\%$）均处于次优位置，**最优混合比约为 $\\rho \\approx 75$–$80\\%$ 的 MoE 专家比例**，可在相同计算预算下额外降低验证损失 $\\Delta = 0.0139$。

**训练 vs 推理的分离**

- **训练时**：Engram 参数分布在多卡上，通过 **All2All 通信**同步
- **推理时**：Engram 大部分数据 **Offload 到 Host 内存**（Memory Hierarchy），仅关键部分留在 Device 计算，大幅降低显存开销

**性能表现**（Engram-27B，激活参数 3.8B）：

| 基准 | Dense-4B | MoE-27B | **Engram-27B** | Engram-40B |
|------|----------|---------|----------------|------------|
| MMLU | 54.2 | 58.7 | **60.4** | 61.8 |
| C-Eval | 56.1 | 60.3 | **62.7** | 64.1 |
| TriviaQA-ZH | 48.3 | 52.9 | **55.6** | 57.2 |

> 注意：Engram 目前在 DeepSeek-V4 中**尚未实际使用**，但已有研究机构在进行相关探索。该技术代表了从"纯 Transformer 架构"向"混合架构"演进的一个方向。

（参考：DeepSeek-V4 Technical Report [2606.19348]；社区讨论与实验验证）

<p align="center"><img src="assets/engram-arch.jpg" alt="Engram Architecture" style="max-width:100%"></p>
<p align="center"><em>图：Engram 模块架构 — 2-Gram/3-Gram Embedding 经 Hash → Concat → Linear → Conv 融合到主路</em></p>

Attention 是 Transformer 架构的核心计算原语，也是"Attention Is All You Need"名字的来源。本节从直觉出发，逐步深入到数学形式、工程实现与现代变体。

### 2.2.1 Attention 的直觉：Q/K/V 检索类比

要理解 Attention，最自然的类比是**检索系统**（Retrieval System）：

| 概念 | 检索系统 | Attention | 含义 |
|------|---------|-----------|------|
| **Query（Q）** | 搜索关键词 | 当前位置发出的"寻找信号" | "我正在找什么" |
| **Key（K）** | 数据库索引 | 每个位置提供的"特征标签" | "我是什么类型的信息" |
| **Value（V）** | 数据库记录 | 每个位置携带的"实际内容" | "我有什么要说" |

**Attention 的三步计算流程**：

```
输入：一组 Query token Q（当前要处理的位置）
     一组 Key-Value 对（上下文中的所有位置）

步骤 1：计算相似度
  对每个 Q，与所有 K 做点积 → 得到相似度矩阵 S
  S_{ij} = Q_i · K_j    表示"第 i 个 token 对第 j 个 token 有多感兴趣"

步骤 2：softmax 归一化
  对每一行做 softmax → 将相似度转为概率分布（每行求和=1）
  缩放因子 1/√d_k 防止大维度下点积过大

步骤 3：加权聚合
  用概率权重对 V 做加权求和 → 第 i 个输出是对所有 V 的软组合
  输出_i = Σ_j 概率_{ij} · V_j
```

> **工程直觉**：Attention 是**软查找（Soft Lookup）**。传统数据库检索返回**一条**最匹配的记录；Attention 返回**所有记录的概率加权平均**——权重由 Query 与 Key 的匹配程度决定。这使得梯度可以流经整个检索过程，实现端到端学习。

**Self-Attention vs Cross-Attention**：

- **Self-Attention**（自注意力）：$Q, K, V$ 都来自**同一个序列**。每个 token 关注序列中的所有 token（包括自己）。这是现代 Decoder-Only 模型的注意力方式，用于建立序列内部依赖关系。
- **Cross-Attention**（交叉注意力）：$Q$ 来自当前序列，$K, V$ 来自**另一个序列**（如 Encoder 输出或外部上下文）。原始 Transformer 的 Decoder 通过 Cross-Attention 关注 Encoder 的完整编码。

现代 LLM（GPT、LLaMA、Qwen、DeepSeek）由于采用 Decoder-Only 架构，不使用 Cross-Attention，所有注意力都是 Self-Attention。

### 2.2.2 Scaled Dot-Product Attention

Self-Attention 采用 Scaled Dot-Product 作为相似度计算方式：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

其中 $Q \in \mathbb{R}^{n \times d_k}$, $K \in \mathbb{R}^{m \times d_k}$, $V \in \mathbb{R}^{m \times d_v}$。

#### 缩放因子 $\sqrt{d_k}$ 的数学原理

为什么需要除 $\sqrt{d_k}$？假设 $Q, K$ 的各分量独立、均值为 0、方差为 1，则点积 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 的方差为 $d_k$。当 $d_k$ 较大（如 128）时，点积值可能落在大约 $[-30, 30]$ 的范围。进入 softmax 后，大值对应的概率趋近于 1，其余趋近于 0 ——梯度消失（softmax 处于饱和区）。

除 $\sqrt{d_k}$ 将方差拉回 1，使点积落在合理的数值范围，梯度顺畅。

#### 计算复杂度

$$O(n \cdot m \cdot d_k)$$

对于 Self-Attention，$n = m$，复杂度为 $O(n^2 \cdot d_k)$。序列长度的**二次复杂度**是 Transformer 处理长上下文的核心瓶颈，直接推动了 MQA/GQA/MLA/CSA 等压缩变体的发展。

#### 注意力矩阵的几何直觉

将 $A = \text{softmax}(QK^T / \sqrt{d_k})$ 称为注意力矩阵（$n \times m$）。矩阵的第 $i$ 行表示第 $i$ 个位置的注意力分布：

- **对角线附近权重高**：相邻 token 之间有强局部依赖（语法、短语）
- **长距离依赖稀疏但关键**：代词与先行词、从句结构、远距离共现
- **低频位置的"汇集效应"**：某些 token（如句号、特殊分隔符）可能被很多位置关注

（参考：Vaswani et al., 2017, "Attention Is All You Need" [1706.03762]）

### 2.2.3 Causal Mask：Decoder-Only 的基石

Decoder-Only 模型的生成是**自回归**的：第 $t$ 步只能基于前 $t-1$ 步的信息，不能"偷看"未来。Causal Mask（因果掩码）是实现这一约束的机制。

#### 下三角掩码矩阵

Causal Mask 是一个 $n \times n$ 的二值矩阵，允许每个位置只关注**当前及之前**的位置：

```
        Token位置
        0  1  2  3  4
    0 [ 1  0  0  0  0 ]  ← 位置0只能看自己
    1 [ 1  1  0  0  0 ]  ← 位置1可以看0和1
    2 [ 1  1  1  0  0 ]  ← 位置2可以看0,1,2
    3 [ 1  1  1  1  0 ]
    4 [ 1  1  1  1  1 ]
```

**实现方式**：在 softmax 之前，将未来位置（$j \gt i$）的注意力分数设为 $-\infty$：

$$\text{mask}_{ij} = \begin{cases} 0 & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}$$

$$\text{Attention}_{\text{causal}}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + \text{mask}\right)V$$

因为 $\exp(-\infty) = 0$，被掩码位置的注意力权重为零。

#### Causal Mask 的双重意义

1. **训练时**：保证模型不会"作弊"——预测第 $i$ 个 token 时不能依赖第 $i+1$ 个及之后的 token。同时使**并行训练**成为可能：一次前向计算所有位置的损失（Teacher Forcing）。
2. **推理时**：保证自回归生成的一致性——每一步只能基于已生成的内容，训练和推理的行为完全对齐。

> **关键洞察**：因果掩码是 Transformer 的"不对称性"来源。Attention 本身是对称的（$Q_i$ 和 $K_j$ 的相似度只取决于它们的内容，不取决于顺序），掩码打破了对称性，使模型只能从过去流向未来。位置编码（§2.3）提供"有多远"的信息，因果掩码提供"方向"的约束。

### 2.2.4 Multi-Head Attention（MHA）

#### 为什么需要多个头？

单头 Attention 存在一个根本局限：**每个 token 只能表达一种注意力模式**。但语言是立体的——一个 token 可能需要同时关注：
- 句法结构（名词-冠词关系）
- 语义关联（代词-指代对象）
- 位置邻近（局部 N-gram）

多个注意力头并行运行，每个头学习**不同的注意力模式**（相当于多个"滤波器"），输出拼接后融合。

#### 公式

$$\text{MHA}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O$$

$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

其中 $W_i^Q, W_i^K, W_i^V \in \mathbb{R}^{d \times d_k}$，$W^O \in \mathbb{R}^{h d_v \times d}$，通常 $d_k = d_v = d / h$。

#### 参数量分析

以 LLaMA-7B 为参考（$d=4096, h=32, d_k=128$）：

| 投影 | 计算 | 参数量 |
|------|------|--------|
| Q 投影 | $d \times h \cdot d_k$ | $4096 \times 4096 \approx 16.8M$ |
| K 投影 | 同上 | $\approx 16.8M$ |
| V 投影 | 同上 | $\approx 16.8M$ |
| **QKV 合计** | $3 \times 16.8M$ | **≈ 50.3M** |
| Output 投影 | $h \cdot d_k \times d$ | $\approx 16.8M$ |
| **MHA 总计** | | **≈ 67.1M / 层** |

Attention 参数通常占总参数的 **约 1/3**（FFN 占 2/3，7B 模型总参 ~7B / 32 层 ≈ 219M 每层，67M / 219M ≈ 31%）。

#### 注意力头的"专业化"现象

大量研究发现，经过训练的不同注意力头会自发形成功能分化：

| 头类型 | 注意力模式 | 功能猜测 | 发现者 |
|--------|-----------|---------|--------|
| **对角线头** | 集中在邻近 token | 局部语法特征（N-gram、词性） | Clark et al. (2019) |
| **前向/后向头** | 关注句首/句尾 | 句子范围语义聚合 | Vig & Belinkov (2019) |
| **特殊 token 头** | 关注分隔符、BOS | 充当"无操作"注意力通道 | Kovaleva et al. (2019) |
| **全局头** | 均匀分布 | 捕捉整个序列的平均表征 | — |
| **遥相关头** | 跨越大段距离 | 代词消解、长距离依赖 | — |

然而，**这种专业化并非显式设计，而是训练中自发涌现**。实践中的一个重要推论是：并非所有头都同等重要——部分头可以剪枝而几乎不影响性能（Michel et al., 2019），这也是 MQA/GQA 压缩在理论上可行的基础。

#### 头数与维度的工程选择

| 参数 | 小 | 大 | 现代主流选择 |
|------|----|----| -------------|
| 头数 $h$ | 更少的内存 + 更快的计算 | 更丰富的注意力模式 | 32（7B）/ 64（70B+） |
| 每头维度 $d_k$ | $d$ 固定时，$h$ 越多 $d_k$ 越小 | 更大的维度表达力更强 | $d_k=128$（$d=4096, h=32$） |

> **设计直觉**：$h$ 和 $d_k$ 的乘积恒定（$h \cdot d_k = d$），这是一个权衡。头太少 → 模式单调；头太多 → 每头维度太窄，单个头的表达力不足。32 头 × 128 维是经过大量实验收敛的"甜点"。

（参考：Vaswani et al., 2017, "Attention Is All You Need" [1706.03762]；Michel et al., 2019, "Are Sixteen Heads Really Better than One?" [1905.10650]；Clark et al., 2019, "What Does BERT Look At? An Analysis of BERT's Attention" [1906.04341]）

### 2.2.5 注意力变体：MQA / GQA

#### Multi-Query Attention (MQA)

Shazeer (2019) 提出 MQA，核心思想是让所有 Query 头共享同一组 $K, V$：

- Query heads: $h$ 个（不变）
- Key/Value heads: **1 个**（共享）

$$\text{KV Cache 减少倍率} = h$$

MQA 大幅降低了 KV Cache 和访存带宽需求，但实验表明共享所有 $K, V$ 会导致质量下降，尤其在需要精细注意力分配的任务上。

（参考：Shazeer, 2019, "Fast Transformer Decoding: One Write-Head is All You Need" [1911.02150]）

#### Grouped-Query Attention (GQA)

Ainslie et al. (2023) 提出 GQA 作为 MHA 和 MQA 的中间方案。它将 $h$ 个 Query 头分为 $g$ 组，每组共享一个 $K, V$ 头：

$$
\begin{aligned}
h_{\text{query}} &= h \\
h_{\text{kv}} &= g \quad (\text{通常 } g \ll h)
\end{aligned}
$$

- $g = h$：等价于 MHA
- $g = 1$：等价于 MQA
- $g = 8$（LLaMA 2 70B 采用 $h=64, g=8$）：合理折中

**KV Cache 减少**：$h/g$ 倍，同时注意力质量损失远小于 MQA。

**当前主流选择**：LLaMA 2/3、Qwen 2.5、Mistral 等均采用 GQA。通常 $g$ 取 8，$h$ 取 64 或 32。

（参考：Ainslie et al., 2023, "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" [2305.13245]）

**对比总结**：

| 指标 | MHA | GQA | MQA |
|-----|-----|-----|-----|
| KV Cache 开销 | 高 | 中 ($h/g$) | 低 ($1/h$) |
| 注意力质量 | 最优 | 接近 MHA | 有损失 |
| 典型使用者 | GPT-3 | LLaMA 2/3, Qwen | Falcon |
| 推理加速 | 无 | 显著 | 最大 |

### 2.2.6 Multi-Head Latent Attention (MLA)

DeepSeek-V2 (2024) 提出 MLA，是 Attention 领域的一项重要创新。MLA 的核心思想是**对 KV 进行低秩压缩**，在保证注意力质量的前提下大幅压缩 KV Cache。

**原理**：
- 不是直接缓存完整的 $K, V$ 矩阵，而是缓存一个 **压缩后的潜在向量（latent vector）**
- 推理时先对潜在向量解压缩，再参与注意力计算

$$
k_j = W_{UK} \cdot \text{LN}(W_{DK} \cdot h_j) + k_j^{\text{res}}
$$

其中 $W_{DK}$ 是下投影矩阵（压缩），$W_{UK}$ 是上投影矩阵（解压缩），压缩后的向量维度远小于原始 $d_k$。

**效果**（DeepSeek-V2 报告）：
- KV Cache 仅需 V1 的 ~**25%**
- 注意力质量与标准 MHA 相当
- 对长上下文场景的推理效率提升显著

**演化和局限**：DeepSeek-V3 进一步优化 MLA。MLA 需要精心设计的上/下投影，且解压缩操作增加了少量计算开销，但整体而言是 IO-bound 推理场景的巨大胜利。

（参考：DeepSeek-AI, 2024, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model" [2405.04434]；DeepSeek-AI, 2024, "DeepSeek-V3 Technical Report" [2412.19437]）

### 2.2.7 FlashAttention 系列

FlashAttention（Dao et al., 2022–2024）是 Attention 计算的一种 **IO-aware** 精确实现，在不近似 Attention 结果的前提下显著加速训练和推理。

#### 核心思想

传统 Attention 实现在 HBM（高带宽显存）和 SRAM（片上缓存）之间有频繁的读写操作：

```
标准实现:
  Q, K, V 从 HBM 读取 → 计算 S = QK^T → 写回 HBM
  S 从 HBM 读取 → softmax → P → 写回 HBM
  P 从 HBM 读取 → O = PV → 写回 HBM
  HBM 读写: O(N^2) 次

FlashAttention:
  Tiling（分块计算）→ 在 SRAM 上完成子块 softmax → 写回 HBM
  避免 S 和 P 的完整 HBM 读写
  HBM 读写: O(N^2 / M) 次 (M 为 SRAM 大小)
```

#### 版本演进

| 版本 | 核心改进 | 关键贡献 |
|------|---------|---------|
| v1 (2022) | Tiling + Recomputation | 证明 IO-aware 算法可实现精确 Attention |
| v2 (2023) | 减少非因果 masking 开销 + 更好的线程束并行 | 2× v1 速度 |
| v3 (2024) | FP8 低精度 + Async 异步处理 | 进一步利用硬件特性提升吞吐 |

（参考：Dao et al., 2022, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" [2205.14135]；Dao, 2023, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning" [2307.08691]）

### 2.2.8 稀疏注意力机制全景 🔥

MoE 架构日趋成熟后，2025 年各大厂商的注意力优化重新回到 Attention 层本身。当序列长度达到 128K 甚至 1M 级别时，标准 Attention 的 $O(n^2)$ 复杂度和 KV Cache 的 $O(n)$ 显存成为核心瓶颈。稀疏注意力（Sparse Attention）通过只计算部分 QK 对的注意力分数，在精度损失可控的前提下大幅降低计算量和显存。

截至 2025 年中，稀疏注意力的实现路线收敛为三大方向：

```
稀疏注意力三大路线

┌─────────────────┐  ┌──────────────────┐  ┌───────────────────┐
│  SWA 截断        │  │  Top-K 筛选       │  │  压缩             │
│  (Sliding Window)│  │  (Token/Block级)  │  │  (Linear Attn)    │
├─────────────────┤  ├──────────────────┤  ├───────────────────┤
│ 固定窗口大小      │  │ 动态选择重要 token │  │ 低秩/核函数近似    │
│ KV Cache O(W)    │  │ KV Cache O(top-k) │  │ KV Cache O(压缩后) │
├─────────────────┤  ├──────────────────┤  ├───────────────────┤
│ MiMo (128-token) │  │ DSA (token级)     │  │ MLA (低秩压缩)     │
│ Infini-Attention │  │ MoBA (block级)    │  │ GatedDeltaNet     │
│                  │  │ MSA (GPU优化)     │  │ KDA               │
│                  │  │ HySparse (Oracle) │  │ Lightning Attn    │
└─────────────────┘  └──────────────────┘  └───────────────────┘
```

#### DSA / LSA：DeepSeek 稀疏注意力（Token 级 Top-K）

DeepSeek-V4 系列（arXiv 2606.19348）引入 **CSA + HCA** 混合注意力（详见 §2.2.9），而其后续工作 **FlashMemory-DeepSeek-V4**（arXiv 2606.09079）进一步提出 **Lookahead Sparse Attention (LSA)**——一种更激进的 token 级稀疏方案。

LSA 的核心：用一个 **Neural Memory Indexer** 主动预测未来的上下文需求，仅保留 query-critical 的 KV chunk 在 GPU 显存中。

```
LSA 工作流程

  Neural Memory Indexer
    ├── 学习预测：哪些历史 token 对未来 query 重要
    ├── 输出：Query-Critical KV Chunks
    └── 仅保留预测的 chunks 在 GPU 显存
                │
                ▼
  Sparse Attention（仅对保留的 chunks 计算）
    ├── KV Cache 大幅缩减
    └── 1M token 上下文中，仅需 10% KV Cache
```

**DeepSeek-V4 的关键数据**（来自论文）：

| 指标 | DeepSeek-V4-Pro | DeepSeek-V4-Flash |
|------|:--------------:|:-----------------:|
| 总参数量 | 1.6T | 284B |
| 激活参数量 | 49B | 13B |
| 上下文长度 | 1M tokens | 1M tokens |
| 注意力架构 | CSA + HCA | CSA + HCA |
| 优化器 | Muon | Muon |
| 预训练数据 | 32T+ tokens | 32T+ tokens |
| vs V3.2 (1M ctx) | 27% FLOPs, 10% KV Cache | — |

#### MoBA：MoE Block Attention（Block 级 Top-K）

MoBA（Mixture of Block Attention）将稀疏注意力的粒度从 token 提升到 **block**。受 MoE 路由机制启发，将 KV 序列划分为固定大小的块，通过 gating 网络选择最相关的块参与注意力计算。

```
MoBA 工作流程

  KV 序列 ──▶ 划分 Block(大小 B) ──▶ [Block1] [Block2] ... [BlockN]
                                          │
                    ┌─────────────────────┘
                    ▼
  Query tokens ──▶ Gating Network ──▶ Block 选择概率
                         │
                         │ Mean-Pool(Q) dot Mean-Pool(K_block)
                         ▼
                    Top-K blocks 选中
                         │
                         ▼
              Sparse Attention (仅选中的 blocks)
```

**MoBA 的关键设计**：

| 设计点 | 方案 | 说明 |
|--------|------|------|
| 块大小 | 通常 64–256 tokens | 平衡粒度和效率 |
| 得分计算 | Mean-Pool(Q) · Mean-Pool(K_block) | 块级别的点积相似度 |
| K 值 | 通常 4–16 个块 | 覆盖 25%–100% 的上下文 |
| 优势 | 块级连续访问 | GPU 友好的内存访问模式 |

#### MSA：MiniMax Sparse Attention（GPU 优化 Block 级）

MiniMax-M3 的 MSA 针对 GPU 硬件特性做了专门优化：

- **Max-Pool 打分**：使用块内 Key 的 max-pool（而非 MoBA 的 mean-pool）计算 Query-Block 相似度。Max-pool 对异常值更敏感，能更好地捕捉关键 token
- **Exp-Free Top-K**：直接用原始得分排序取 top-k，**跳过 softmax** 归一化步骤，在 GPU 上节省显著的算力
- **Block 级连续访问**：选中的块在显存中连续排列，最大化 GPU 带宽利用率

#### HySparse：复用全注意力分数作 Oracle

HySparse 的核心创新——**零额外计算的 token 选择**：

```
HySparse 架构

  全注意力层 (Full Attention)
    ├── 正常计算 QK^T → 得到完整注意力分数
    ├── 聚合为 Block-level scores
    └── 传递给后续稀疏层作为 Oracle
                │
                ▼
  稀疏注意力层 × N (Sparse Attention)
    ├── 复用上一全注意力层的 block scores
    ├── Top-K 选择重要 blocks
    ├── 仅对被选 blocks 计算注意力
    ├── SWA 分支：小窗口滑动注意力（保持局部上下文）
    └── 融合：Sparse(全局) + SWA(局部) → 输出
```

**跨层 KV Cache 共享**：稀疏注意力层直接复用前一个全注意力层的 KV Cache，自身不产生新的全局 KV 存储——显著降低长序列推理的显存占用。

| 维度 | LSA | MoBA | MSA | **HySparse** |
|------|-----|------|-----|-------------|
| 选择机制 | Neural Indexer 预测 | Gating 路由 | Max-Pool 无 softmax | **复用已有分数** |
| 额外参数 | 需要（Indexer） | 需要（Gating） | 不需要 | **零** |
| 额外计算 | 中等 | 中等 | 低 | **仅 Top-K** |
| KV Cache | 10% of full | 每层独立 | 每层独立 | **跨层共享** |
| 粒度 | Token 级 | Block 级 | Block 级 | Block 级 |

#### GatedDeltaNet / KDA：线性注意力路线

在 SWA 和 Top-K 之外，第三条路线是通过**线性注意力**（Linear Attention）将 $O(n^2)$ 降为 $O(n)$：

- **GatedDeltaNet (GDN)**：在 DeltaNet 基础上引入门控机制，通过状态空间模型（SSM）隐式压缩历史信息。每次更新只维护一个固定大小的隐藏状态，复杂度与序列长度线性相关
- **KDA（Kernelized Delta Attention）**：用核方法近似 softmax 注意力，将 $QK^T$ 的计算转化为核函数的内积，避免显式计算 $n \times n$ 矩阵
- **Lightning Attention**：MiniCPM-5 采用的技术路线——将 softmax 注意力转换为线性复杂度的 Lightning Attention，成本极低

> **线性注意力的权衡**：不可避免会造成信息丢失，在超长任务中对效果影响较大。目前更多用于推理效率要求极高的场景（如端侧部署），而非追求极致精度的训练场景。

#### 各模型注意力方案速查

| 模型 | 注意力方案 | 类别 | 特点 |
|------|-----------|------|------|
| DeepSeek-V4 | CSA + HCA + LSA | Top-K + 压缩 | 1.6T/49B, Muon, 1M ctx, 10% KV Cache |
| MiMo-V2 | SWA:GQA = 5:1 | SWA 截断 | 128 token 窗口 + Attention Sink Bias |
| GLM-5 | MLA → DSA | 压缩 → Top-K | 架构演进：GQA→MLA→DSA |
| MiniMax-M3 | MSA | Block Top-K | Max-Pool + exp-free top-k |
| Kimi-K2 | MLA + MuonClip | 压缩 | MLA 低秩压缩 |
| Qwen 3.5 | Gated-Attention | 门控 | 全系列采用门控注意力 |
| MiniCPM-5 | InfLLM-V2 + Lightning Attn | Top-K + 线性 | 混合：稀疏 + 线性注意力 |
| 美团 LongCat | MLA 架构 | 压缩 | 借鉴 DeepSeek MLA |

---

#### RULER Benchmark：注意力方案实证对比

RULER 是专门评估长上下文语言模型能力的基准测试，涵盖多种长度的序列任务。下表展示了不同注意力机制在 RULER 上的实测数据：

| 模型配置 | 规模 | 上下文 | 注意力 | S1 | S2 | S3 | MK1-3 | MQ | VT | CWE | FWE | **Total** |
|---------|------|--------|--------|----|----|----|-------|----|----|-----|-----|----------|
| 7B Dense | 7B | 16K | Full-Attn | — | — | — | — | — | — | — | — | 88.7 |
| 7B Dense | 7B | 16K | Hybrid SWA | — | — | — | — | — | — | — | — | 89.2 |
| **7B Dense** | 7B | 16K | **HySparse** | — | — | — | — | — | — | **60.8** | — | **94.1** |
| 80B MoE | 80B | 32K | Full-Attn | — | — | — | — | — | — | — | — | 91.3 |
| 80B MoE | 80B | 32K | Hybrid SWA | — | — | — | — | — | — | — | — | 90.8 |
| **80B MoE** | 80B | 32K | **HySparse** | — | — | — | — | — | — | **70.2** | — | **95.6** |

**关键发现**：

1. **HySparse 在长上下文任务上全面优于 Full-Attn 和 Hybrid SWA**，在 7B 规模上领先 5.4 分（94.1 vs 88.7），在 80B MoE 上领先 4.3 分（95.6 vs 91.3）
2. **SWA 在小模型上有微弱优势**（89.2 vs 88.7），但在大模型上与 Full-Attn 接近
3. **CWE（Common Word Extraction）任务**是稀疏注意力的薄弱环节——HySparse 在 7B/16K 上仅 60.8 分，说明极端的信息检索任务仍对上下文完整性有要求

> 训练细节：7B 模型先在 1T tokens (8K 序列) 预训练，再在 200B tokens (32K 序列) 微调；80B MoE 模型在 500B tokens (32K 序列) 训练。

（参考：HySparse Technical Report [2602.03560]；RULER: What's the Real Context Size of Your Long-Context Language Models? [Hsieh et al., 2024]）

---

### 2.2.9 DeepSeek-V4 Hybrid Attention: CSA + HCA 🔥

DeepSeek-V4（2025/2026）在 MLA 基础上进一步革新，提出 **混合注意力架构**（Hybrid Attention），由两种压缩注意力机制组成：

#### Compressed Sparse Attention (CSA)

- 对 KV Cache 沿序列维度进行**查询相关的稀疏压缩**
- 压缩率 $m$ 约为 4 倍
- 通过选择性地保留与当前 Query 最相关的 KV 压缩块来实现稀疏性
- 等价于一种**查询相关的 Top-K 压缩注意力**

#### Heavily Compressed Attention (HCA)

- 与 CSA 相同的压缩理念，但**压缩率更为激进**
- 压缩率 $m' = 128$，即 128 个 KV 压缩为 1 个表征
- 保留 dense attention（不稀疏化），但因为压缩率极高，计算量大幅降低
- 适用于捕获全局粗略语义，而非细粒度局部模式

**CSA + HCA 混合工作流**：

```
给定 100 万 token 输入:
  CSA:  1M / 4 ≈ 250K compressed tokens (细粒度，局部)
  HCA:  1M / 128 ≈ 7.8K compressed tokens (粗粒度，全局)
两者输出拼接后参与后续计算
```

**效果**（DeepSeek-V4 报告）：
- 百万 token 上下文推理时，仅需 V3 的 **27% 单 token 推理 FLOPs**
- KV Cache 降至 V3 的 **10%**
- 1M 上下文成为常规可用资源

> ⚠️ CSA 和 HCA 的完整算法细节待 DeepSeek-V4 论文全文（arXiv:2606.19348 — 当前为摘要版）。已有信息：CSA 利用 Query-Key 相似度选择 Top-K 压缩块，HCA 采用固定压缩率 128x 的 dense pooling。

**MLA / DSA / CSA / HCA 架构对比**

DeepSeek 系列在注意力机制上的演进体现了"压缩 × 稀疏"两个维度的组合优化：

| 方案 | 版本 | 核心机制 | 压缩率 | KV Cache | 稀疏性 | 适用层 | Decode 复杂度 |
|------|------|---------|--------|----------|--------|--------|-------------|
| **MLA** | V2/V3/V4 | 低秩投影（隐向量） | 无（固定维度） | 512 维 | 无 | 所有层 | $O(S)$ |
| **DSA** | V3.2 | Lightning Indexer + Top-K 选择 | 无压缩 | 动态 topk | Token 级稀疏 | 所有层 | $O(\text{topk})$ |
| **CSA** | V4 C128A | Token 级压缩 + Top-K 选择 | **128:1** | 584B / CR | 块级稀疏 | 深层 | $O(W + \text{topk})$ |
| **HCA** | V4 C4A | 重度 Token 压缩 + SWA | **4:1** | 584B / CR | 无稀疏 | 中间层 | $O(W + \text{comp})$ |

**设计逻辑**：
- **MLA** 提供 baseline 压缩（固定低秩投影），适合所有层
- **DSA** 在 MLA 基础上叠加稀疏选择（Lightning Indexer 预测重要 KV），兼顾精度与效率
- **CSA** 用于深层：极高压缩率（128:1）+ Top-K 稀疏，专注于长程全局信息
- **HCA** 用于中间层：中等压缩率（4:1）+ 滑动窗口，保留局部细粒度依赖

（参考：DeepSeek-AI, 2025/2026, "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence" [2606.19348]）

<p align="center"><img src="assets/csa-arch.jpg" alt="CSA Architecture" style="max-width:49%;display:inline-block"><img src="assets/hca-arch.jpg" alt="HCA Architecture" style="max-width:49%;display:inline-block"></p>
<p align="center"><em>图：CSA（左）— 128:1 压缩率 + Top-K 选择；HCA（右）— 4:1 压缩率 + SWA 窗口</em></p>

### 2.2.10 注意力机制选型总结

| 方案 | 复杂度 | KV Cache | 精度损失 | 最适合 |
|------|--------|---------|---------|--------|
| MHA（全注意力） | $O(n^2 d)$ | $O(nhd)$ | 无 | 训练、短序列 |
| GQA | $O(n^2 d_k)$ | $O(n g d_k)$ | 极小 | 推理优化 |
| MLA | $O(n^2 d_{\text{latent}})$ | $O(n d_{\text{latent}})$ | 极小 | 推理 + 长上下文 |
| SWA | $O(n W d)$ | $O(W h d)$ | 中（丢失远距离） | 超长序列推理 |
| LSA（Token Top-K） | $O(n K d)$ | $O(K h d)$ (10%) | 低 | 训练 + 推理 |
| MoBA/MSA（Block Top-K） | $O(n K B d)$ | $O(K B h d)$ | 低 | GPU 推理 |
| HySparse（Oracle） | $O(n K B d)$ | 跨层共享 | 低 | 最佳效率比 |
| GatedDeltaNet/KDA | $O(n d^2)$ | $O(d^2)$ | 中–高 | 端侧/极致效率 |
| FlashAttention | $O(n^2 d)$ | $O(n h d)$ | 无 | 训练标配 |

---

## 2.3 位置编码

由于 Self-Attention 本身是**置换等变**的（permutation equivariant），必须额外注入序列中 token 的位置信息。

### 2.3.1 绝对位置编码（原始 Transformer）

Vaswani et al. (2017) 使用正弦/余弦函数生成位置编码：

$$
PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d})
$$
$$
PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d})
$$

**局限**：
- 无法处理超过训练时最大长度的序列
- 每个位置有固定编码，缺乏相对位置信息

### 2.3.2 Rotary Position Embedding (RoPE) ⭐

RoPE（Su et al., 2021）是当前最广泛使用的位置编码方案，被 LLaMA、Qwen、DeepSeek、Mistral 等主流模型采用。

**核心思想**：通过**旋转矩阵**将位置信息注入 Query 和 Key 的向量表示中。

#### 数学原理

对第 $m$ 个位置的 token，其 $d$ 维向量按 $d/2$ 对 2D 子空间进行旋转：

$$
R_m = \bigoplus_{i=1}^{d/2} \begin{pmatrix}
\cos(m\theta_i) & -\sin(m\theta_i) \\
\sin(m\theta_i) & \cos(m\theta_i)
\end{pmatrix}
$$

其中 $\theta_i = 10000^{-2i/d}$，与原始 Transformer 的正弦编码频率一致。

位置编码后的 Attention 分数：

$$
q_m^T k_n = (R_m x_q)^T (R_n x_k) = x_q^T R_m^T R_n x_k = x_q^T R_{n-m} x_k
$$

关键性质：**内积只依赖于相对位置** $(n-m)$，而非绝对位置。

#### 几何直观

RoPE 将每个 token 的 Query/Key 向量在 2D 子空间上按位置角度旋转。维度越低（$i$ 越小），旋转频率越快—相当于低位维度编码短程位置关系，高位维度编码长程位置关系。

#### 外推能力

RoPE 天然支持一定程度的长度外推，但训练长度外的位置仍可能导致性能下降。改进方案包括：
- **NTK-aware 扩展**：通过修改 $\theta_i$ 的缩放来允许更大的旋转角度范围
- **YaRN** (Yet another RoPE extensioN method)：改进 NTK 缩放策略

（参考：Su et al., 2021, "RoFormer: Enhanced Transformer with Rotary Position Embedding" [2104.09864]）

### 2.3.3 ALiBi

ALiBi（Press et al., 2021）采用更简单的方案：不修改 Q/K 本身，而是在 Attention 分数上添加**线性偏置**：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + \text{bias}\right) V
$$

其中 $\text{bias}_{ij} = -m \cdot |i-j|$，$m$ 为每个 Attention 头特定的斜率。

ALiBi 的优势是**外推能力极强**—在短序列上训练的模型可直接外推至更长的序列。BLOOM 模型采用了 ALiBi。

（参考：Press et al., 2021, "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation" [2108.12409]）

---

## 2.4 前馈网络与激活函数

前馈网络（Feed-Forward Network, FFN）是 Transformer 中 Attention 模块之外的另一核心计算组件。激活函数作为 FFN 的"非线性灵魂"，其选择深刻影响模型容量、训练稳定性与推理效率。

### 2.4.1 FFN 在 Transformer 中的角色

Attention 负责在 token **之间**交换信息（跨序列维度的混合），FFN 则负责在每个 token **内部**进行特征变换（沿隐藏维度的处理）。两个模块交替协作：

| 模块 | 操作维度 | 信息范围 | 计算模式 |
|------|---------|---------|---------|
| Attention | 序列维度 $(n \times d)$ | Token 间交互 | 加权求和（线性组合） |
| FFN | 隐藏维度 $(d \to d_{\text{ff}} \to d)$ | 单 token 内变换 | 非线性映射（升维 + 激活 + 降维） |

FFN 的两步操作可以理解为：

1. **升维投影** $(d \to d_{\text{ff}})$：将 token 的表征映射到更高维空间，使不同特征模式更容易被分离
2. **非线性激活**：引入非线性决策边界（见 §2.4.2）
3. **降维投影** $(d_{\text{ff}} \to d)$：将处理后信息压缩回原始维度，通过残差连接与 Attention 输出融合

这一模式与**核方法**（kernel method）有深层联系——升维-滤波-降维是隐式的高维特征映射。

### 2.4.2 激活函数的作用与数学意义

#### 为什么需要非线性？

如果去除激活函数，两层线性变换可以合并为一层：

$$W_2 \cdot (W_1 x + b_1) + b_2 = (W_2 W_1) x + (W_2 b_1 + b_2)$$

即**任意深度的线性网络等价于单层线性变换**——深度毫无意义。激活函数引入非线性，使多层网络可以逼近任意复杂函数（Universal Approximation Theorem）。

#### 激活函数的本质作用

在 LLM 的 FFN 中，激活函数承担以下具体角色：

**① 特征选择（Feature Gating）**
将升维后的特征向量中"有用"的部分保留，"无用"的部分抑制。ReLU 的硬门控（正保留，负归零）和 Swish 的软门控（负值小幅通过）都是特征选择的实现。

**② 引入稀疏性（Sparsity）**
ReLU 在正半轴恒等输出、负半轴输出零，天然产生稀疏激活——每次前向传播只有约 50% 的神经元被激活。稀疏性在 MoE 模型中进一步放大，成为控制计算量的关键机制。

**③ 控制梯度流动（Gradient Flow）**
激活函数的导数决定了反向传播时梯度的行为。理想激活函数应在有效输入区间保持导数为 1 附近，避免梯度爆炸或消失。

> **工程直觉**：激活函数的选择本质上是在"信息保留"和"非线性引入"之间做权衡。ReLU 丢失了负半轴全部信息但梯度简单；GELU 平滑地保留部分负值信息但计算略贵；SwiGLU 用参数化门控进一步精细控制信息流。

### 2.4.3 标准 FFN 与 ReLU

原始 Transformer（Vaswani et al., 2017）使用 **ReLU（Rectified Linear Unit）**：

$$\text{ReLU}(x) = \max(0, x)$$

标准两层 FFN：

$$\text{FFN}_{\text{ReLU}}(x) = W_2 \cdot \text{ReLU}(W_1 x + b_1) + b_2$$

**优点**：
- **计算最简**：只需一次比较运算，无需指数/三角函数
- **梯度稳定**：导数为 0（$x \lt 0$）或 1（$x \gt 0$），正半轴梯度不衰减
- **天然稀疏**：负半轴全零输出，激活稀疏度约 50%，间接带有正则化效果

**关键缺陷**：
- **Dying ReLU**：如果更新使某个神经元对所有输入都输出负值，其梯度永久为零，神经元"死亡"不再学习。这对大模型是大问题——深层 Transfomer 训练中 ReLU 神经元的死亡率可达 10-40%
- **非零均值输出**：ReLU 输出均值为正，导致后续层输入偏移，增加归一化压力
- **无负信息传递**：负值信息完全丢弃，对需要精细区分负相关性特征的任务可能不利

GPT-1/2 和早期 LLaMA 使用 ReLU，后续模型普遍迁移到 GELU 或 SwiGLU。

### 2.4.4 GELU（Gaussian Error Linear Unit）

GELU（Hendrycks & Gimpel, 2016）是 ReLU 的**平滑概率版本**，被 BERT、GPT-3 等广泛采用。

**定义**：

$$\text{GELU}(x) = x \cdot \Phi(x)$$

其中 $\Phi(x)$ 是标准正态分布的累积分布函数（CDF）。直观理解：GELU 按照输入值**大于零的概率**对输入进行缩放——值越大概率越接近 1（保留），值越小概率越接近 0（抑制）。

**实用近似**（避免昂贵的 $\Phi$ 计算）：

$$\text{GELU}(x) \approx 0.5x \left(1 + \tanh\left(\sqrt{2/\pi}\,(x + 0.044715 x^3)\right)\right)$$

**与 ReLU 的对比**：

| 性质 | ReLU | GELU |
|------|------|------|
| 原点处 | 不可导（拐点） | **光滑可导** |
| 负半轴 | 完全截断 | **保留部分负值**（概率衰减） |
| 梯度 | 0 或 1（阶梯） | **连续渐变** |
| 稀疏性 | ~50% 硬零 | ~50% 近似零（软稀疏） |
| 计算开销 | $O(1)$ 比较 | $O(1)$ 含 $\tanh$ |

**为什么 GELU 优于 ReLU**：平滑性使梯度流更稳定，负半轴的软保留让模型可以学习"某特征不出现"的负信息。在大模型训练中这有利于深层梯度传播。

（参考：Hendrycks & Gimpel, 2016, "Gaussian Error Linear Units (GELUs)" [1606.08415]）

### 2.4.5 Swish / SiLU

Swish（Ramachandran et al., 2017）是 Google 通过**自动搜索**发现的激活函数：

$$\text{Swish}(x) = x \cdot \sigma(\beta x)$$

其中 $\sigma$ 为 sigmoid 函数 $\sigma(z) = 1 / (1 + e^{-z})$。当 $\beta=1$ 时称为 **SiLU（Sigmoid Linear Unit）**，是实践中使用的形式：

$$\text{SiLU}(x) = \frac{x}{1 + e^{-x}}$$

**关键数学性质**：

- **非单调性**：在 $x \approx -1.28$ 处有极小负值，然后上升。这意味着 Swish 可以在一定负值范围内保留信息，但在较大负值时**反转符号**——这类似于"微调"门控
- **自门控（Self-Gating）**：不需要额外参数即可实现对输入的自适应缩放，$\sigma(x)$ 作为软门控
- **平滑且处处可导**：利于 SGD 优化和深层网络训练
- **非零均值但近似零**：输出均值略为正，比 ReLU 更平衡

**为什么 Swish 有效**（来自 Swish 论文的实验结论）：
- 较深网络（40+ 层）中 Swish 的梯度保持优于 ReLU 和 GELU
- 自门控机制允许网络动态调整非线性强度
- 负值区域的极小值充当"负反馈"机制——对强负信号产生小幅反向响应

（参考：Ramachandran et al., 2017, "Searching for Activation Functions" [1710.05941]）

### 2.4.6 Gated FFN 与 SwiGLU

现代 LLM 全面采用 **Gated FFN** 结构，将**门控机制**与激活函数组合：

$$
\text{FFN}_{\text{gate}}(x) = W_2 \cdot (\sigma(W_{\text{gate}} x) \odot W_1 x)
$$

其中 $\sigma$ 为激活函数，$\odot$ 为 element-wise 乘法。相比标准 FFN，Gated FFN 增加了一个独立的权重矩阵 $W_{\text{gate}}$ 作为**门控分支**。

**门控分支的数学意义**：$W_{\text{gate}} x$ 学习对 $W_1 x$ 的每个维度的"重要性权重"，激活函数 $\sigma$ 将其映射到合适的门控范围（如 $[0,1]$ 或 $[0, \infty)$）。这相当于把"特征计算"和"特征选择"解耦到两套独立的参数中。

**SwiGLU**（Noam Shazeer, 2020）使用 Swish 作为门控激活函数：

$$
\text{SwiGLU}(x) = W_2 \cdot (\text{SiLU}(W_{\text{gate}} x) \odot W_1 x)
$$

**SwiGLU 的直觉**：$W_1 x$ 负责计算特征向量，$W_{\text{gate}} x$ 经 SiLU 软门控后决定每个特征维度保留多少。相比 ReLU 的硬截断，SiLU 的平滑门控允许信息按比例通过而非全有全无。

**参数量与补偿策略**：

标准 FFN 有 2 个矩阵（$W_1 \in \mathbb{R}^{d \times d_{\text{ff}}}, W_2 \in \mathbb{R}^{d_{\text{ff}} \times d}$）；
SwiGLU 有 3 个矩阵（增加 $W_{\text{gate}} \in \mathbb{R}^{d \times d_{\text{ff}}}$）。

参数量增加约 50%（3 vs 2），为维持计算量一致，模型将中间维度压缩：

| 配置 | 中间维度 | 参数量（相对于标准 FFN $4d$） |
|------|---------|----------------------------|
| 标准 FFN (ReLU) | $d_{\text{ff}} = 4d$ | 基准（2 个 $4d^2$ 矩阵） |
| SwiGLU (typical) | $d_{\text{ff}} = 2.67d \approx \frac{8}{3}d$ | 约相同（3 个 $\frac{8}{3}d^2$ = $8d^2$） |
| SwiGLU (LLaMA) | $d_{\text{ff}} = 2.75d$ | 约 +3% |

LLaMA 系列采用 $d_{\text{ff}} = \frac{8}{3}d \approx 2.67d$，使 SwiGLU 的总参数量与 $4d$ 的标准 FFN 基本持平。

### 2.4.7 激活函数选型：ReLU → GELU → SwiGLU 的演进

#### 纵向对比

| 激活函数 | 类型 | 数学形式 | 计算开销（FLOPs） | 梯度行为 | 典型使用者 | 质量（评测） |
|---------|------|---------|-----------------|---------|-----------|------------|
| **ReLU** | 硬截断 | $\max(0,x)$ | 最低（比较） | 阶梯（0/1），易 Dying | GPT-1/2 | 基准 |
| **GELU** | 平滑概率门控 | $x\Phi(x)$ | 中等（含 tanh） | 连续渐变，无死区 | BERT, GPT-3 | +2-5% ReLU |
| **SiLU/Swish** | 自门控平滑 | $x\sigma(x)$ | 中等（含 sigmoid） | 非单调，负向微调 | 部分实验 | 同 GELU |
| **SwiGLU** | 参数化门控 | $W_2 \cdot (\text{SiLU}(W_g x) \odot W_1 x)$ | 最高（3 个矩阵乘） | 门控+激活联合梯度 | **LLaMA, Qwen, DeepSeek, PaLM** | +3-8% GELU |

> SwiGLU 的"最佳"地位在 PaLM 论文（Chowdhery et al., 2022）的实验中被系统验证：在相同参数量下 SwiGLU 比 ReLU 和 GELU 持续取得更低困惑度。这一结果奠定了 SwiGLU 作为现代 LLM 标准配置的地位。

#### 为什么会这样演进？

```
ReLU (2017)
  │ 缺陷：Dying ReLU + 无负信息 → 深层网络不稳定
  ▼
GELU (2016/2019)
  │ 改进：平滑 + 负值保留 → 更稳定的梯度流
  ▼
SwiGLU (2020/2022)
  │ 改进：参数化门控 → 特征计算与特征选择解耦
  ▼
SwiGLU + GQA + RMSNorm + Pre-Norm = 现代 LLM 标准架构 (2023-)
```

这条演进路径的核心驱动力是：**模型越深、参数量越大，对梯度稳定性和信息精细度的要求越高**。ReLU 在浅层网络（12 层）上足够，但扩展到 80 层时就成为瓶颈。

#### 工程选择的实用准则

| 场景 | 推荐的激活函数 | 理由 |
|------|--------------|------|
| 从零训练大模型（1B+） | **SwiGLU** | 质量最优，已经是行业标准 |
| 小模型快速验证（<100M） | ReLU 或 GELU | 计算更轻，参数量少 |  
| 微调已有模型 | **保持原架构** | 改变激活函数需要重新预训练 |
| 低延迟推理（移动端） | ReLU | 可在特定硬件上融合计算优化 |

（参考：Chowdhery et al., 2022, "PaLM: Scaling Language Modeling with Pathways" [2204.02311]；Touvron et al., 2023, "LLaMA: Open and Efficient Foundation Language Models" [2302.13971]；Shazeer, 2020, "GLU Variants Improve Transformer" [2002.05202]）

---

## 2.5 归一化与残差连接

### 2.5.1 LayerNorm vs RMSNorm

**LayerNorm**（原始 Transformer）将每个 token 的表征归一化到零均值、单位方差：

$$
\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta
$$

**RMSNorm**（Zhang & Sennrich, 2019）简化方案，只对均方根归一化，移除均值中心化：

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\text{mean}(x^2) + \epsilon}} \odot \gamma
$$

- 约 **节省 5-10% 的 LayerNorm 计算时间**
- LLaMA 系列、Qwen、DeepSeek 等主流模型全面采用 RMSNorm
- 实验中质量与 LayerNorm 相当

（参考：Zhang & Sennrich, 2019, "Root Mean Square Layer Normalization" [1910.07467]）

### 2.5.2 Pre-Norm vs Post-Norm

**Post-Norm**（原始 Transformer 方案）：

$$\text{output} = \text{LayerNorm}(x + \text{Sublayer}(x))$$

**Pre-Norm**（现代 LLM 方案）：

$$\text{output} = x + \text{Sublayer}(\text{LayerNorm}(x))$$

| 方案 | 优势 | 劣势 | 使用者 |
|------|------|------|--------|
| Post-Norm | 梯度流经过 Norm | 深层训练不稳定，需 warmup | 原始 Transformer |
| **Pre-Norm** | **训练稳定**，深层可直接训练 | Norm 在残差路径外，理论上稍弱 | **LLaMA, GPT, Qwen, DeepSeek** |

Pre-Norm 是使模型能够稳定扩展到数百层的关键设计决策。

### 2.5.3 Manifold-Constrained Hyper-Connections (mHC) 🔥

DeepSeek-V4 提出 mHC，是对传统残差连接的革新。其核心缺陷诊断和解决方案如下：

#### 传统残差连接的问题

在标准 Pre-Norm 中，残差流（residual stream）的宽度等于隐藏层维度 $d$。这意味着：
- $d$ 被 Attention 和 FFN 的计算效率约束（不能"太大"）
- 但残差流需要承载所有层之间的信息传递——信息容量受 $d$ 约束
- 两者之间的矛盾导致"要么牺牲计算效率，要么牺牲信息容量"

#### mHC 核心思想：超宽残差流

mHC 将残差流的宽度从 $d$ **解耦**出来，允许一个**更宽的残差流宽度** $d_r$（ultra-wide residual stream）：

- 残差流独立扩展（$d_r \gt d$），提高信息容量
- Attention/FFN 的输入/输出通过投影矩阵适配
- 约束残差流位于某个**低维流形**上（manifold-constrained），防止维度灾难

这实际上引入了 **"第三维缩放轴"**——传统 LLM 扩展维度为深度（层数）和宽度（$d$），mHC 增加了残差流宽度 $d_r$ 作为新的可扩展维度。

#### 效果

- 解耦了"计算效率"和"信息容量"之间的绑定关系
- 残差流可以承载更丰富的跨层信息
- 与 DeepSeek-V4 的整体百万 token 上下文能力相配合

（参考：DeepSeek-AI, 2025/2026, "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence" [2606.19348]）

---

## 2.6 Mixture of Experts (MoE)

MoE 是当前大模型扩展的主要技术路线，通过条件计算（conditional computation）在控制推理成本的同时大幅增加总参数量。

### 2.6.1 MoE 基础原理

MoE 层用一组 **专家网络** 替换标准 FFN，并通过一个 **Router（门控网络）** 决定每个 token 由哪些专家处理：

```
Input → Router → Top-K 专家加权求和 → Output
                    │           │
                   Expert1    ExpertK
```

**数学形式**：

$$y = \sum_{i=1}^K G_i(x) \cdot E_i(x)$$

其中 $G_i(x)$ 是 Router 为第 $i$ 个专家分配的权重，$E_i(x)$ 是第 $i$ 个专家的输出。

**Top-K 路由**是最广泛使用的策略：

$$G(x) = \text{softmax}(\text{TopK}(x \cdot W_g, k))$$

其中 $\text{TopK}(v, k)$ 保留最大的 $k$ 个 logits，其余设为 $-\infty$。

### 2.6.2 Load Balancing Loss

MoE 的核心工程挑战是 **专家负载不均衡**——Router 可能倾向于把大部分 token 分配给少数几个专家。解决方法是添加辅助损失：

$$
L_{\text{balance}} = \alpha \cdot N \sum_{i=1}^N f_i \cdot P_i
$$

其中 $f_i$ 是分配给第 $i$ 个专家的 token 比例，$P_i$ 是 Router 分配给第 $i$ 个专家的平均门控概率，$N$ 是专家数，$\alpha$ 是权重系数。

DeepSeek-V3 进一步使用 **device-level auxiliary loss**，将负载均衡目标从"跨 expert"扩展到"跨设备的 token 数均衡"，以减少通信瓶颈。

**Top-1 LBL：针对极致稀疏的负载均衡变体 🔥**

当 MoE 稀疏度极高（如 Sigma-MoE-Tiny 的 96 选 1）时，传统 LBL 在模型低层会**失效**——Router 对尚未充分训练的底层表示缺乏判别力，LBL 的偏差反而误导了负载分配。

Top-1 LBL 直接优化所有专家节点间 **token 分配比例的 L2 范数**，绕过传统 LBL 的优化偏差：

$$\text{LBL}_{\text{top-1}} = N_E \cdot \left\| \hat{f} - \bar{p}_{\text{top-1}} \right\|_2^2$$

其中：

- $\hat{f}_i = \frac{1}{N_B} \sum_{t=1}^{N_B} \mathbb{1}[\text{argmax}(\text{logits}_t) = i]$：实际 token 分配比例
- $\bar{p}_{\text{top-1}} = \frac{1}{N_B} \sum_{t=1}^{N_B} \text{softmax}(\text{logits}_t / \tau)_{\text{max}}$：用温度缩放 Softmax 近似的可微门控概率
- $N_E$：专家数，$N_B$：batch token 数，$\tau$：温度参数

**关键设计**：由于直接的 token 分配比例 $\hat{f}_i$ 不可微（含 argmax），Top-1 LBL 使用带温度缩放的 Softmax 门控概率 $\bar{p}_{\text{top-1}}$ 作为可微近似。这使得梯度可以流过 Router，实现端到端优化。

**渐进式稀疏化训练**：在 Sigma-MoE-Tiny 中，Top-1 LBL 配合渐进式策略使用——训练初期在低层激活更多专家以稳定路由学习，后期逐步过渡到目标稀疏度。

### 2.6.3 MoE 架构演进

| 模型 | 年份 | 专家数 | Top-K | 关键创新 |
|------|------|--------|-------|---------|
| Sparsely-Gated MoE (Shazeer et al.) | 2017 | 可变 | 可变 | 首次将 MoE 应用于 RNN-based 语言模型 |
| Switch Transformer (Fedus et al.) | 2022 | 可变 | **Top-1** | 极简路由 + 模型扩展至 1.6T 参数 |
| ST-MoE (Zoph et al.) | 2022 | 可变 | Top-2 | Router Z-loss 稳定性优化 |
| **DeepSeekMoE** | 2024 | 可变 | Top-2~6 | **细粒度专家 + 共享专家隔离** |
| Mixtral 8×7B (Mistral) | 2024 | 8 | Top-2 | 首个高质量开源 MoE 模型 |
| Qwen2-MoE | 2024 | 可变 | Top-2 | 细粒度 MoE + GQA |

（参考：Fedus et al., 2022, "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity" [2101.03961]；DeepSeek-AI, 2024, "DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models" [2401.06066]）

### 2.6.4 细粒度 MoE（DeepSeekMoE）

DeepSeekMoE 引入了两个关键设计：

**① 细粒度专家分割（Fine-grained Expert Segmentation）**

将标准 MoE 的专家数量大幅增加，同时降低每个专家的容量。例如将 8 个"粗"专家拆分为 64 个"细"专家。细粒度专家组合更丰富（65× 更多组合），能实现更精细的知识分区。

**② 共享专家隔离（Shared Expert Isolation）**

设置若干**共享专家**，所有 token 都必须经过（不参与路由选择），用于捕获所有 token 共享的通用知识。剩余的**路由专家**负责特定领域的知识。

```
DeepSeekMoE Layer:
  Input → [Shared Experts (所有 token 必经)]
        → [Router → Top-K Fine-grained Experts]
        → 输出 = SharedExpert(x) + Σ Router_i(x) · Expert_i(x)
```

**效果**：在同等总参数量下，DeepSeekMoE 比标准 MoE 的专家 specialization 更高，下游任务质量更好。

### 2.6.5 DeepSeek-V3/V4 的 MoE 实践

| 指标 | DeepSeek-V3 | DeepSeek-V4-Pro |
|------|-------------|-----------------|
| 总参数量 | 671B | **1.6T** |
| 激活参数量 | 37B | **49B** |
| 专家架构 | Fine-Grained MoE + Shared Expert | Fine-Grained MoE + **Hybrid Attention 协同** |
| 总专家数 | 256 (路由) + 1 (共享) | 未公开（大幅增加） |
| Top-K | 8 | 未公开 |

MoE 与 §2.2.9 节介绍的 CSA/HCA 混合注意力协同工作，使 V4-Pro 达到 1.6T 参数量但仅激活 49B，推理效率极高。

**DeepSeek-V4 层配置**

V4 在不同深度使用不同的 FFN 类型，以平衡容量与效率：

- **L0–L2**（浅层）：**Dense FFN (SwiGLU)** — 浅层特征尚不丰富，MoE 路由难以有效区分，用密集 FFN 避免路由噪声
- **L3–L60**（中深层）：**MoE** — 256 个路由专家 + 1 个共享专家，Top-8 路由，使用 Sigmoid 门控

**MegaMoE：fp4 专家量化 🔥**

DeepSeek-V4 引入 **MegaMoE** 模式，将专家网络的参数压缩至 **fp4（4-bit 浮点）**精度。配合专用的评分函数 `sqrtsoftplus`（而非标准 Softmax），在保持路由质量的同时大幅降低专家参数的显存占用。启用 MegaMoE 时强制要求：
- `scoring_func = "sqrtsoftplus"`（非标准 Softmax，针对 fp4 优化的门控函数）
- `expert_dtype = "fp4"`

这使得单卡可容纳更多专家，减少跨设备通信开销，是 DeepSeek-V4 实现 1.6T 总参数的关键技术之一。

---

### 2.6.6 极致稀疏 MoE：Sigma-MoE-Tiny 🔥

Sigma-MoE-Tiny（2025.12）探索了 MoE 稀疏度的极限——**96 个专家中每 token 仅激活 1 个**，总参数 20B 仅激活 0.5B，达到 40:1 的总激活比，为当前开源模型的最高稀疏度。

```
Sigma-MoE-Tiny 架构

  Token ──▶ Router ──▶ 96 个专家 ──▶ 选 1 个 ──▶ FFN 计算
                │
                │ 渐进式稀疏化训练
                ▼
        初期：低层激活更多专家（如 4 个）
        后期：逐步过渡到目标稀疏度（1 个）
```

**核心挑战与解决方案**：

| 挑战 | 方案 |
|------|------|
| 低层负载均衡损失失效 | 训练初期在低层激活更多专家（如 4 个），后期逐步过渡到 1 个 |
| 路由坍缩 | 渐进式稀疏化训练策略 + 辅助负载均衡损失 |
| 推理效率 | GQA + QK-Norm，减少注意力计算量 |
| 长上下文扩展 | 多阶段课程学习：4K → 128K，逐步扩展序列长度 |

**关键启示**：当 MoE 稀疏度达到极致时，传统的负载均衡损失（Load Balance Loss）在低层会失效——因为低层特征尚未分化，所有 token 倾向于选择同一个专家。渐进式稀疏化（progressive sparsification）是解决这一问题的有效策略。


## 2.7 现代主流 LLM 架构对比

| 组件 | LLaMA 3.1 405B | Qwen 2.5 72B | DeepSeek-V3 | **DeepSeek-V4-Pro** | GPT-4（推测） |
|------|---------------|-------------|-------------|-------------------|--------------|
| Attention | GQA (64h, 8g) | GQA | MLA | **CSA + HCA** | 混合（推测） |
| Position | RoPE | RoPE | RoPE | RoPE | 未知 |
| Norm | RMSNorm (Pre) | RMSNorm (Pre) | RMSNorm (Pre) | RMSNorm (Pre) | 未知 |
| Activation | SwiGLU | SwiGLU | SwiGLU | SwiGLU | 未知 |
| MoE | ✗ | ✗ | ✓ Fine-Grained | **✓ Fine-Grained** | ✓（推测） |
| Residual | Pre-Norm | Pre-Norm | Pre-Norm | **mHC Hyper-Connections** | 未知 |
| 总/激活参数 | 405B / 405B | 72B / 72B | 671B / 37B | **1.6T / 49B** | ~1.7T（推测） |
| 上下文长度 | 128K | 128K | 128K | **1M** | 128K |

> 注：GPT-4 的架构细节未公开，表中为社区推测，仅作参考。

---

## 参考来源

> 本参考列表按引用顺序排列，标注了每个来源在本文中用于的节段。

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al., NeurIPS 2017. [Used for: §2.1, §2.2.1, §2.2.2, §2.2.4, §2.3.1]
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — Radford et al., OpenAI 2018/2019 (GPT/GPT-2). [Used for: §2.1.2]
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) — Brown et al., NeurIPS 2020 (GPT-3). [Used for: §2.1.2]
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) — Shazeer, 2019. [Used for: §2.2.5]
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) — Ainslie et al., EMNLP 2023. [Used for: §2.2.5]
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) — DeepSeek-AI, 2024. [Used for: §2.2.6]
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — DeepSeek-AI, 2024. [Used for: §2.2.6, §2.6.4, §2.6.5]
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) — DeepSeek-AI, 2025/2026. [Used for: §2.2.9, §2.5.3, §2.6.5]
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) — Dao et al., NeurIPS 2022. [Used for: §2.2.7]
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) — Dao, 2023. [Used for: §2.2.7]
- [Are Sixteen Heads Really Better than One?](https://arxiv.org/abs/1905.10650) — Michel et al., NeurIPS 2019. [Used for: §2.2.4]
- [What Does BERT Look At? An Analysis of BERT's Attention](https://arxiv.org/abs/1906.04341) — Clark et al., ACL 2019. [Used for: §2.2.4]
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — Su et al., 2021. [Used for: §2.3.2]
- [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409) — Press et al., ACL 2021. [Used for: §2.3.3]
- [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311) — Chowdhery et al., JMLR 2022. [Used for: §2.4.2, §2.4.7]
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) — Touvron et al., 2023. [Used for: §2.4.2, §2.4.7]
- [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415) — Hendrycks & Gimpel, 2016. [Used for: §2.4.4]
- [Searching for Activation Functions](https://arxiv.org/abs/1710.05941) — Ramachandran et al., 2017. [Used for: §2.4.5]
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) — Shazeer, 2020. [Used for: §2.4.6, §2.4.7]
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) — Zhang & Sennrich, NeurIPS 2019. [Used for: §2.5.1]
- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961) — Fedus et al., ICML 2022. [Used for: §2.6.3]
- [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066) — DeepSeek-AI, ACL 2024. [Used for: §2.6.4]
- [LLaMA 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288) — Touvron et al., 2023. [Used for: §2.7]
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) — Bai et al., 2024. [Used for: §2.7]

> ⚠️ CSA/HCA 的完整算法细节待 DeepSeek-V4 论文全文发布后进一步核实。§2.6.5 中 V4 的专家数、Top-K 等参数目前仅有社区推测，官方未正式披露。
