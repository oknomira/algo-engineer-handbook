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
Input Tokens → Embedding → [Decoder Layer × N] → LM Head → Output Logits
                              │
                    ┌─────────┴──────────┐
                    │  Attention Block     │
                    │  (Self-Attention +   │
                    │    Position Enc)     │
                    │         ↓            │
                    │  Normalization       │
                    │         ↓            │
                    │  Residual Add        │
                    │         ↓            │
                    │  FFN Block           │
                    │  (SwiGLU/ Gated FFN) │
                    │         ↓            │
                    │  Normalization       │
                    │         ↓            │
                    │  Residual Add        │
                    └─────────────────────┘
```

**关键设计要素**（本章逐节展开）：
1. Attention 机制的类型与变体
2. 位置编码方案
3. 前馈网络与激活函数选择
4. 归一化与残差连接设计
5. 可选的 Mixture-of-Experts 扩展

---

## 2.2 Attention 机制

Attention 是大模型的核心计算原语。这一节从标准形式出发，逐步展开到现代 LLM 使用的各种高效变体。

### 2.2.1 Scaled Dot-Product Attention

标准 Attention 计算公式：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

其中 $Q \in \mathbb{R}^{n \times d_k}$, $K \in \mathbb{R}^{m \times d_k}$, $V \in \mathbb{R}^{m \times d_v}$。$\sqrt{d_k}$ 是缩放因子，防止点积随维度增长过大导致 softmax 进入梯度饱和区。

**计算复杂度**：$O(n^2 \cdot d_k)$ — 序列长度的二次复杂度是 Transformer 扩展长上下文的核心瓶颈。

（参考：Vaswani et al., 2017, "Attention Is All You Need" [1706.03762]）

### 2.2.2 Multi-Head Attention (MHA)

MHA 将 $Q, K, V$ 投影到 $h$ 个不同的子空间，在每个头上独立计算 Attention，然后拼接并投影回原始维度：

$$\text{MHA}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O$$

$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

其中 $W_i^Q, W_i^K, W_i^V \in \mathbb{R}^{d \times d_k}$，$W^O \in \mathbb{R}^{h d_v \times d}$。

**参数量分析**（以 $d=4096, h=32, d_k=128$ 为例）：
- QKV 投影：$3 \times d \times (h \cdot d_k) = 3 \times 4096 \times 4096 \approx 50M$ 参数
- Output 投影：$(h \cdot d_k) \times d = 4096 \times 4096 \approx 16.8M$ 参数

**KV Cache 开销**：每个生成的 token 需缓存所有 $h$ 个头的 $K, V$，对于 $L$ 层模型、序列长度 $n$，总缓存量为 $2 \times L \times h \times d_k \times n \times \text{bytes\_per\_elem}$。这是长上下文推理的主要显存压力来源。

### 2.2.3 注意力变体：MQA / GQA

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

### 2.2.4 Multi-Head Latent Attention (MLA)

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

### 2.2.5 DeepSeek-V4 Hybrid Attention: CSA + HCA 🔥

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

> ⚠️ 待验证：CSA 和 HCA 的具体压缩策略细节（与具体实现相关）建议在论文全文发布后进一步核实。

（参考：DeepSeek-AI, 2025/2026, "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence" [2606.19348]）

### 2.2.6 FlashAttention 系列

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

### 2.4.1 标准 FFN

原始 Transformer 使用两层全连接 + ReLU 激活：

$$\text{FFN}(x) = W_2 \cdot \text{ReLU}(W_1 x + b_1) + b_2$$

其中输入维度 $d$，中间隐藏维度 $d_{\text{ff}}$ 通常为 $4d$。

### 2.4.2 Gated FFN 与 SwiGLU

现代 LLM（如 LLaMA、Qwen、DeepSeek、PaLM）全面采用 **Gated FFN** 结构：

$$
\text{FFN}_{\text{gate}}(x) = W_2 \cdot (\sigma(W_{\text{gate}} x) \odot W_1 x)
$$

其中 $\sigma$ 为激活函数，$\odot$ 为 element-wise 乘法。

**SwiGLU**（LLaMA 系列使用，Noam Shazeer 提出）是 gated FFN 的一种特例，使用 Swish 激活：

$$
\text{SwiGLU}(x) = W_2 \cdot (\text{Swish}(W_{\text{gate}} x) \odot W_1 x)
$$

其中 $\text{Swish}(x) = x \cdot \sigma(x)$，$\sigma$ 是 sigmoid 函数。

**SwiGLU vs GELU vs ReLU**：

| 激活函数 | 质量 | 计算开销 | 使用模型 |
|---------|------|---------|---------|
| ReLU | 基准 | 最低 | GPT-2/3（早期） |
| GELU | 优于 ReLU | 中等 | BERT, GPT-3 |
| SwiGLU | **最佳**（通常） | 最高（3个矩阵乘法） | **LLaMA, PaLM, Qwen, DeepSeek** |

> SwiGLU 比标准 FFN 多一个权重矩阵 $W_{\text{gate}}$，参数量约增加 33%。LLaMA 通过减小中间维度来补偿（$d_{\text{ff}} \approx 2.7d$ 而非 $4d$）。

（参考：Chowdhery et al., 2022, "PaLM: Scaling Language Modeling with Pathways" [2204.02311]；Touvron et al., 2023, "LLaMA: Open and Efficient Foundation Language Models" [2302.13971]）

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

- 残差流独立扩展（$d_r > d$），提高信息容量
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

MoE 与 2.2.5 节介绍的 CSA/HCA 混合注意力协同工作，使 V4-Pro 达到 1.6T 参数量但仅激活 49B，推理效率极高。

---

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

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al., NeurIPS 2017. [Used for: §2.1, §2.2.1, §2.2.2, §2.3.1]
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — Radford et al., OpenAI 2018/2019 (GPT/GPT-2). [Used for: §2.1.2]
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) — Brown et al., NeurIPS 2020 (GPT-3). [Used for: §2.1.2]
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) — Shazeer, 2019. [Used for: §2.2.3]
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) — Ainslie et al., EMNLP 2023. [Used for: §2.2.3]
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) — DeepSeek-AI, 2024. [Used for: §2.2.4]
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — DeepSeek-AI, 2024. [Used for: §2.2.4, §2.6.4, §2.6.5]
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) — DeepSeek-AI, 2025/2026. [Used for: §2.2.5, §2.5.3, §2.6.5]
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) — Dao et al., NeurIPS 2022. [Used for: §2.2.6]
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) — Dao, 2023. [Used for: §2.2.6]
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — Su et al., 2021. [Used for: §2.3.2]
- [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409) — Press et al., ACL 2021. [Used for: §2.3.3]
- [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311) — Chowdhery et al., JMLR 2022. [Used for: §2.4.2]
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) — Touvron et al., 2023. [Used for: §2.4.2]
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) — Zhang & Sennrich, NeurIPS 2019. [Used for: §2.5.1]
- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961) — Fedus et al., ICML 2022. [Used for: §2.6.3]
- [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066) — DeepSeek-AI, ACL 2024. [Used for: §2.6.4]
- [LLaMA 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288) — Touvron et al., 2023. [Used for: §2.7]
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) — Bai et al., 2024. [Used for: §2.7]

> ⚠️ 待验证：CSA/HCA 的具体压缩策略细节建议在 DeepSeek-V4 论文全文发布后进一步核实。§2.6.5 中 V4 的专家数、Top-K 等未公开参数待补充。
