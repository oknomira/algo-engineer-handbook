# 推理

> 推理（Inference）是训练完成后模型真正上线的环节。与训练不同，推理对**延迟（Latency）、吞吐（Throughput）、显存（Memory）**有严格约束。本章覆盖从 Decoding 策略到推理系统架构的完整链路。

---

## 9.1 Decoding 策略

### 9.1.1 Greedy Decoding vs 随机采样

| 策略 | 做法 | 适用场景 | 问题 |
|------|------|---------|------|
| **Greedy** | 每次选 $\arg\max P(x_t \| x_{\lt t})$ | 确定性输出（代码、翻译） | 重复、缺乏创造力 |
| **随机采样** | 从概率分布中随机抽取 | 对话、创意写作 | 可能输出低概率 token |

### 9.1.2 Top-K 采样

只保留概率最高的 $K$ 个 token，将它们的概率重归一化后采样：

$$
P'(x_i) = \frac{P(x_i)}{\sum_{j \in \text{TopK}} P(x_j)} \cdot \mathbb{1}[x_i \in \text{TopK}]
$$

- $K=1$ 等价于 Greedy
- $K=40$（常规对话）或 $K=100$（创意生成）

**局限**：$K$ 是固定值，对于不同位置的分布可能太紧或太松。

### 9.1.3 Top-p（Nucleus）采样

动态选择累积概率超过阈值 $p$ 的最小 token 集合：

$$
\text{TopP}(p) = \min\{V' \subseteq V \mid \sum_{x \in V'} P(x) \ge p\}
$$

- $p=0.9$：保留占总概率 90% 的最小 token 集合
- Top-p 比 Top-K 更自适应——分布尖锐时保留少，分布平滑时保留多

### 9.1.4 Temperature 缩放

在 softmax 前用温度 $T$ 缩放 logits：

$$
P(x_i) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

- **$T=0$** → Greedy（$\lim_{T \to 0^+}$ 时 One-hot）
- **$T=1$** → 原始模型分布
- **$T \gt 1$** → 分布更均匀（更多样）
- **$0 \lt T \lt 1$** → 分布更尖锐（更确定性）

**工程实践**：推理时通常 $T \in [0.6, 1.0]$，超过 1.2 后质量显著下降。

### 9.1.5 Mirostat（Ouroboros）

一种自适应 Temperature 算法，实时监控生成文本的 surprise 值，动态调整 $T$ 使输出的 surprise 稳定在目标值附近。适用于需要控制生成"意外性"的场景。

### 9.1.6 Beam Search

维护 $B$ 个候选序列（beam），每个 step 从 $B \times V$ 个选项中保留 top-B 个。常用于翻译、摘要等结构输出。

- **优势**：比 Greedy 更优
- **劣势**：$O(B \cdot L)$ 显存和计算量，不适合长序列

---

## 9.2 KV Cache 机制

### 9.2.1 为什么需要 KV Cache

自回归解码中，生成第 $t$ 个 token 时需要 Attention 到所有前置 token。如果不缓存，每步都要重新计算所有前置 token 的 $K, V$——复杂度为 $O(t^2)$。KV Cache 将之前 $t-1$ 步的 $K, V$ 缓存下来，每步只需计算新 token 的 $K, V$，复杂度降至 $O(t)$。

### 9.2.2 KV Cache 大小

$$
\text{KV Cache Size} = 2 \times L \times h \times d_k \times s \times \text{bytes}
$$

其中 $L$ 是层数，$h$ 是 attention heads 数，$d_k$ 是每个 head 的维度，$s$ 是序列长度，2 代表 K 和 V。

以 7B 模型（$L=32, h=32, d_k=128$）、序列长度 4096、BF16（2 bytes）：

$$
\text{KV Cache} = 2 \times 32 \times 32 \times 128 \times 4096 \times 2 \approx \textbf{2.1 GB}
$$

70B 模型（GQA，$h_{\text{query}}=64, h_{\text{kv}}=8, d_k=128$）：

$$
\text{KV Cache} = 2 \times 80 \times 8 \times 128 \times 4096 \times 2 \approx \textbf{1.3 GB}
$$

**关键观察**：70B 使用 GQA（8 KV heads）后 KV 缓存反而比 7B（32 KV heads）更小！KV Cache 是**序列长度 × KV heads** 的线性函数，与总参数量无关。

### 9.2.3 长序列的 KV Cache 挑战

| 序列长度 | 7B (MHA) | 70B (GQA-8) | 总模型参数(BF16) |
|:-------:|:--------:|:----------:|:---------------:|
| 4K | 2.1 GB | 1.3 GB | 14 GB / 140 GB |
| 32K | 16.8 GB | 10.5 GB | 14 GB / 140 GB |
| 128K | 67.1 GB | 41.9 GB | 14 GB / 140 GB |
| 1M | 536.9 GB | 335.5 GB | 14 GB / 140 GB |

**结论**：超长上下文中，KV Cache 是最大的显存瓶颈——远超过模型参数本身。

### 9.2.4 共享 Prefix 与 RadixAttention

- **Shared Prefix**：如果多个请求有相同前缀（如 System Prompt），可以共享 KV Cache——vLLM 的 Automatic Prefix Caching（APC）
- **RadixAttention**（SGLang）：用 Radix Tree 组织 KV Cache，支持更高效的前缀匹配和复用

---

## 9.3 推理加速

### 9.3.1 FlashAttention

FlashAttention 通过 **Tiling**（分块计算）和 **Recomputation**（计算时不写回 HBM）实现：

- **V1**（Dao et al., NeurIPS 2022）：精确 Attention，无近似，2-4x 加速
- **V2**（Dao, 2023）：更好的 warp 利用，非因果优化的 causal masking，2x V1
- **V3**（2024）：FP8 异步处理，H100 上的极致利用

**工程意义**：不仅是加速——FlashAttention 极大减少了 Attention 的内存读写，使长序列训练和推理成为可能。

### 9.3.2 投机解码（Speculative Decoding）

投机解码的核心思想：用一个小模型（Draft Model）快速生成多个候选 token，再用大模型（Target Model）一次验证。

**工作流程**：

```
Draft Model（小，快）  → 生成 K 个候选 token
                          ↓
Target Model（大，慢） → 一次 forward 验证 K 个 token
                          ↓
                       接受通过验证的 token，丢弃被拒绝的
```

**加速条件**：$(K \times (T_{\text{draft}} + T_{\text{verify}}/K) \lt K \times T_{\text{target}})$。draft 越准、draft 模型越小，加速越高。

#### Medusa（arXiv:2401.10774）

在 Target Model 最后层添加多个 **Draft Heads**（轻量 MLP），每个 head 预测未来第 $i$ 个 token：

- 同时生成 $K$ 个候选 token（典型 $K=3$）
- 使用 Tree Attention 一次性验证所有候选路径
- 无需额外训练数据，只需在现有模型上训练 draft heads
- 加速比：约 2-3x

#### Eagle（arXiv:2401.15077）& Eagle2

方法：使用一个**轻量 Transformer** 作为 Draft Model，以 Target Model 的最后一层 hidden state 为输入。

- **Eagle**：用 feature-level 的 hidden state 做 draft，比 token-level 更准确
- **Eagle2**：改进 scoring 机制，减少验证时的计算开销
- 加速比：约 2-4x

#### DSpark / DFlash / Eagle3（DeepSpec, 2025）

DeepSeek 的 **DeepSpec** 框架统一实现了三种 draft 模型。三者的设计哲学正好覆盖了投机解码的完整设计空间：

| 维度 | DSpark | DFlash | Eagle3 |
|:----:|:------:|:------:|:------:|
| **Draft 输入** | Token embeddings | Token embeddings | **Hidden states**（Target Model 内部） |
| **Draft 结构** | 轻量 Transformer（独立参数） | 极简 MLP（轻量参数） | Transformer + 跨层 hidden state fusion |
| **Draft 速度** | 中等 | **极快** | 较慢（需要读取 hidden states） |
| **接受率** | 高（独立学习） | 中（表达能力受限） | **最高**（hidden states 含丰富信息） |
| **总体加速比** | 2-3x | 1.5-2x | **2-4x** |
| **GPU 显存开销** | 需加载独立 draft 参数 | 极小 | 需存储中间 hidden states |
| **部署在** | DeepSeek-V4-Pro-DSpark | 延迟敏感场景 | 高吞吐场景 |

**三者的技术路线差异**：

- **DSpark**：走"独立 draft model"路线，对 Target Model 无侵入。Draft 是独立训练的 Transformer，只接收 Token IDs 作为输入，与 Target Model 完全解耦。优势是部署灵活，劣势是需要额外的模型加载和 KV Cache
- **DFlash**：走"极简 draft"路线，用最小的参数和最少的计算做投机。适合延迟高度敏感的场景——如实时对话中不能容忍明显的 draft 计算延迟
- **Eagle3**：走"特征级 draft"路线，**将 Target Model 的中间 hidden states 作为 draft 的输入**。这打破了传统投机解码中 draft 和 target 的"信息隔离"——draft 可以"看到"target 的内部状态，接受率因此大幅提升

**选择指南**：

> 如果是部署 DeepSeek-V4-Pro → 直接用 `DSpark`（官方支持的开箱方案）。如果是自己的模型 → 从 `Eagle3` 开始（加速比最高）。如果是极低延迟要求 → `DFlash`。

DeepSpec 提供完整的数据准备 → draft 训练 → 评测流水线，并已开源预训练好的 draft checkpoint（支持 Qwen3-4B/8B/14B、Gemma4-12B）。

> **DeepSeek-V4-Pro-DSpark**：V4-Pro 的同一个 checkpoint，附加了 DSpark 投机解码模块。用户无需切换模型即可享受无痛加速。

#### MTP：Multi-Token Prediction（多 Token 预测）🔥

MTP 是一种**训练时**的推测解码范式——模型在训练阶段就学会一次预测多个未来 token，推理时直接利用这个能力加速。

**工作流程**（Verify + Generate 双阶段）：

```
        VERIFY 阶段                          GENERATE 阶段
  ┌──────────────────────┐          ┌──────────────────────┐
  │  Language Model       │          │  Language Model       │
  │  (验证候选 token)      │          │  (从最后 accept 位置  │
  │                       │          │   继续生成 MTP 步)     │
  │  Token i (当前)       │          │                       │
  │  Token i+1 → Accept  ✓│          │  MTP 1 → Token i+4   │
  │  Token i+2 → Accept  ✓│          │  MTP 2 → Token i+5   │
  │  Token i+3 → Reject  ✗│          │  MTP 3 → Token i+6   │
  │  Token i+4 → Abandoned│          │                       │
  └──────────────────────┘          └──────────────────────┘
          ↓                                   ↓
    接受 i+1, i+2                      生成新的 Draft 序列
    从 i+3 重新开始                    (i+4, i+5, i+6)
```

**与 MHA（Multi-Head Attention）的区分**：

MTP 的 "multi-head" 是指模型输出端有多个预测头（prediction heads），每个 head 负责预测未来不同位置的 token——与注意力机制中的多头（MHA）是完全不同的概念。

**关键设计**：

- **Draft 复用**：MTP 生成的草稿序列可以直接用于下一轮的 Verify 阶段，避免额外 draft model 的加载开销
- **权重共享 vs 独立**：MTP 的各层预测头可以共享权重（减少参数）或独立权重（更强表达能力），不同模型有不同的选择
- **密度模式**：MTP 默认对所有 token 做多步预测（dense），但也可以稀疏化——仅对特定 token 开启 MTP 以节省计算

**代表实现**：

| 模型 | MTP 步数 | 特点 |
|------|---------|------|
| **MiMo-V2** | 3 步 | SWA + GQA + MTP，逐步预测 |
| **DeepSeek-V3** | 1 步 | 单步 MTP，配合 DSA 稀疏注意力 |
| **Glam** | 3-4 步 | Google 的多步预测变体 |

**与投机解码的关系**：

MTP 和投机解码（Speculative Decoding）是互补的：
- **投机解码**：推理时的加速技巧，需要额外的 draft model 或 head
- **MTP**：训练时的架构设计，让模型本身具备多步预测能力
- **结合使用**：MTP 训练出的多步预测头可以直接作为投机解码的 draft source，无需额外模型加载，减少显存开销

（参考：MiMo-V2-Flash Technical Report [2601.02780]；DeepSeek-V3 Technical Report [2412.19437]）

<p align="center"><img src="assets/mtp-workflow.jpg" alt="MTP Workflow" style="max-width:100%"></p>
<p align="center"><em>图：MTP 工作流程 — Verify 阶段验证候选 token（Accept/Reject/Abandoned），Generate 阶段生成新 Draft 序列</em></p>

#### Self-Speculative Decoding（arXiv:2307.14111）

使用**同一个模型**的提前退出（Early Exit）作为 draft：Target Model 的浅层输出作为 draft，完整 forward 作为验证。无需额外模型，但受限于同一模型的速度。

### 9.3.3 并行解码技术

- **Lookahead Decoding**：利用 Jacobi 迭代同时预测多个位置的 token，适用于并行批处理
- **Blockwise Parallel Decoding**：将序列分块，块内并行解码

---

## 9.4 量化推理

### 9.4.1 量化概述

量化用更少的比特表示权重/激活值，以精度换取速度+显存。推理量化的目标是在不显著影响质量的前提下，使模型能用更低硬件要求运行。

### 9.4.2 量化方案对比

| 方案 | 精度 | 权重比特 | 激活比特 | 适用场景 |
|:----:|:----:|:--------:|:--------:|---------|
| **INT8** | 高 | 8 | 8/16 | 无损量化的安全选择 |
| **INT4** | 中-高 | 4 | 16 | 常见推理部署 |
| **NF4** | 中-高 | 4 | 16 | QLoRA 训练，非均匀分布 |
| **FP8** | 高 | 8 | 8 | H100 原生支持，训练+推理 |
| **INT3/INT2** | 低 | 2-3 | 16 | 极致压缩，质量损失明显 |

### 9.4.3 主要量化方法

**Weight-Only 量化**：只量化权重，激活保持高精度。

**GPTQ**（Frantar et al., 2023）：基于二阶 Hessian 信息的后训练量化。

- 通过优化 $\min_{\hat{W}} \| W X - \hat{W} X \|^2_F$ 逐列量化权重
- 使用 Hessian 矩阵 $H = X^T X$ 指导量化
- 支持 4-bit 和 3-bit，质量接近原始模型

**AWQ**（Lin et al., 2024）：基于激活值重要性的量化。

- 关键洞察：权重的"重要性"由对应激活值的幅度决定
- 对"重要"channel 保留更高精度（缩放保护）
- 性能优于同等 bit 的 GPTQ，尤其是 W4A16

**SmoothQuant**（Xiao & Lin, 2023）：权重-激活联合量化。

- 将激活值的量化难度"平滑"转移到权重上
- $x' = x / s, W' = W \cdot s$，选择合适的 per-channel 缩放因子 $s$
- 实现 W8A8 的无损推理

**DeepSeek-V4 的混合精度**：

- Expert 参数：**FP4**
- 非 Expert 参数（Attention、Embedding）：**FP8**
- 总有效压缩比约 3.5x

### 9.4.4 量化效果速查

| 量化 | 显存（7B） | 显存（70B） | 质量影响 |
|:----:|:---------:|:----------:|:--------:|
| BF16 | 14 GB | 140 GB | 基线 |
| INT8（W8A16） | 7 GB | 70 GB | 几乎无损 |
| INT4（W4A16） | 3.5 GB | 35 GB | 略微下降 |
| FP8（FP8A8） | 7 GB | 70 GB | 几乎无损 |

---

## 9.5 结构优化

### 9.5.1 MQA / GQA 的推理收益

| 方案 | KV Heads | KV Cache 开销 | 推理加速 |
|:----:|:--------:|:-------------:|:--------:|
| MHA（标准） | $h$ | 基线 | 基线 |
| MQA | 1 | $1/h$ | ~15-20% |
| GQA | $g$ | $g/h$ | ~10-15%（$g=8$ 时） |

MQA 和 GQA 的收益不仅来自 Cache 大小——减少 KV heads 也意味着 Attention 计算量降低。

### 9.5.2 MLA 的 KV Cache 压缩

DeepSeek-V2/V3 的 MLA（Multi-Head Latent Attention）通过**低秩 Key-Value 压缩**：

- 不缓存原始的 $h \times d_k$ 维 K/V
- 而是缓存一个 $d_c \ll h \cdot d_k$ 的 latent 向量
- 推理时从 latent 恢复 K/V

**效果**：KV Cache 降低到 MHA 的 **1/4 到 1/8**，尤其对长上下文收益巨大。

### 9.5.3 DeepSeek-V4 的混合注意力（CSA + HCA）

- **CSA**（Compressed Sparse Attention）：稀疏注意力，只关注部分位置
- **HCA**（Heavily Compressed Attention）：极端压缩的注意力
- 1M 上下文时，单 token 推理 FLOPs 仅 V3.2 的 **27%**，KV Cache 仅 **10%**

### 9.5.4 Continuous Batching

指在推理引擎中，当一个请求的生成完成时，不用等待整个 batch 结束，立即插入新请求。vLLM 的核心创新：

- 显存管理从"预分配固定 slot"改为 **PagedAttention**（按 page 分配）
- 消除了传统 Static Batching 的 GPU 利用率浪费
- 在混合长度请求下吞吐提升 2-4x

---

## 9.6 长上下文推理

### 9.6.1 位置编码外推

当推理序列长度超过训练长度时，模型需要外推能力：

| 方法 | 原理 | 效果 |
|:----:|------|:----:|
| **线性插值（PI）** | 将位置 $m$ 的频率缩放为 $m / \alpha$ | 直接但损失高频分辨率 |
| **NTK-aware** | 调整 RoPE 基频 $\theta$，保持高频分辨率 | 更好，无 Perplexity 退化 |
| **YaRN** | NTK-aware + 注意力温度缩放 | 当前最常用，LLaMA 3 使用 |
| **长上下文继续训练** | 在长序列上继续预训练 | 最可靠但计算昂贵 |

### 9.6.2 KV Cache 压缩

对于不可能缓存完整 KV Cache 的超长上下文，有多种压缩策略：

#### StreamingLLM：注意力沉没（Attention Sink）

Xiao et al. (2023) 发现了一个反直觉的现象：**Transformer 的自回归生成严重依赖序列开头的几个 token**——即使它们的语义已不重要。这些 token 充当了"注意力垃圾桶"（attention sink），吸收了多余的注意力分数。

StreamingLLM 利用这一现象，只保留：
- **Sink tokens**（前 4 个）：充当注意力垃圾桶
- **Recent tokens**（最近 $W$ 个）：提供局部上下文

中间的所有 token 全部丢弃——这是**常数复杂度**的 KV Cache，可以支持无限长序列。

**局限**：丢弃中间 token 意味着无法检索对话早期的具体信息。适合流式对话（局部上下文足够），不适合需要精确引用历史的 QA。

#### H2O：重击手注意力（Heavy Hitter Oracle）

Zhang et al. (2023) 发现：在长序列中，少数 token 贡献了绝大多数注意力分数。这些"重击手"（heavy hitters）是注意力计算的真正参与者。

H2O 在每个注意力头上独立追踪：
1. 记录每个 KV 位置的历史累积注意力分数
2. 保留 top-$K$ 个 heavy hitters + 最近 $W$ 个 token
3. 其余位置从 KV Cache 中驱逐

效果：缓存压缩 2-3x，同时保持注意力质量。H2O 是当前最流行的"智能淘汰"策略。

#### SnapKV：基于 key 重要性的压缩

Li et al. (2024) 提出通过分析 **Key 向量的范数和方向** 来评估每个 KV 位置的重要性，而不是依赖注意力分数（注意力分数本身受限于已缓存的 KV）。SnapKV 能找到在信息层面重要的位置，即使它们当前没有被"关注"。

#### Quest：查询感知的 KV 选择

与 H2O 的"全局重击手"不同，Quest（2024）提出**查询感知**（query-aware）的 KV 缓存策略。对每个新生成的 token，只从 KV Cache 中选择与当前 Query 最相关的 KV 对参与注意力计算，其余跳过。这本质上是将完整的 Attention 替换为 approximate top-$k$ attention。

| 方法 | 策略 | 缓存复杂度 | 信息损失 | 适用场景 |
|:----:|------|:--------:|:------:|---------|
| **StreamingLLM** | Attn Sink + 滑动窗口 | $O(W)$ 常数 | 中间信息全丢 | 流式对话 |
| **H2O** | Heavy Hitter 保留 | $O(K+W)$ sublinear | 冷门位置丢失 | 通用长上下文 |
| **SnapKV** | Key 范数重要性排序 | $O(K+W)$ sublinear | 低范数位置丢失 | 文档 QA |
| **Quantization** | INT8/FP8 量化 K/V | $O(s)$ 2x 压缩 | 精度损失 | 辅助手段 |
| **MLA** (DeepSeek) | 低秩 KV latent 压缩 | $O(s)$ 4-8x 压缩 | 几乎无损 | 训练时已内置 |

**选择建议**：如果能从模型架构层面解决（MLA），就不要在推理时补救（H2O/SnapKV）。MLA 是训练时就设计好的 KV 压缩方案，效果最可靠。H2O 和 SnapKV 是"事后补救"——对没有 MLA 的模型（如 LLaMA）有价值。

---

## 9.7 推理系统架构

### 9.7.1 vLLM

vLLM（Kwon et al., 2023）是目前最广泛使用的开源推理引擎。

**核心设计**：

- **PagedAttention**：将 KV Cache 分页管理，类似操作系统虚拟内存
- **Block Manager**：管理页的分配、释放、共享
- **Automatic Prefix Caching（APC）**：自动检测和复用共享前缀的 KV Cache
- **Continuous Batching**：请求级别的动态调度

**适用**：通用推理、多用户服务、混合负载。

### 9.7.2 TensorRT-LLM

NVIDIA 的推理优化引擎。

**核心设计**：

- **图优化**：将模型编译为优化后的 TensorRT engine
- **INT4/INT8/FP8 量化**：深度集成 NVIDIA 量化工具包
- **In-flight Batching**：类似 vLLM 的连续批处理
- **多 GPU 流水线并行**

**适用**：生产部署、延迟敏感场景、NVIDIA GPU 集群。

### 9.7.3 SGLang

专为大语言模型设计的推理系统。

**核心设计**：

- **RadixAttention**：用 Radix Tree 管理 KV Cache，前缀匹配效率更高
- **Structured Generation**：原生支持 JSON Schema、约束解码
- **Compressed State Management**：减少调度开销

**适用**：结构化输出需求多、前缀共享度高的场景。

### 9.7.4 DeepSeek DeepSpec

DeepSeek 的全栈投机解码框架（开源，MIT License）：

- 三种 draft 模型：Eagle3、DFlash、DSpark
- 完整流水线：数据准备 → draft 训练 → 评测
- 已发布预训练 checkpoint（支持 Qwen3-4B/8B/14B、Gemma4-12B）
- **DeepSeek-V4-Pro-DSpark**：V4-Pro checkpoint 附加 DSpark 模块

---

## 9.8 推理显存估算

### 9.8.1 模型权重

$$
\text{Weights} = N \times \text{bytes per param}
$$

| 精度 | 7B | 13B | 70B | 284B（V4-Flash） | 1.6T（V4-Pro） |
|:----:|:--:|:---:|:---:|:----------------:|:--------------:|
| BF16 | 14 GB | 26 GB | 140 GB | 568 GB | 3.2 TB |
| INT8 | 7 GB | 13 GB | 70 GB | 284 GB | 1.6 TB |
| INT4 | 3.5 GB | 6.5 GB | 35 GB | 142 GB | 0.8 TB |

### 9.8.2 KV Cache（推理时）

$$
\text{KV Cache per Request} = 2 \times L \times h_{\text{kv}} \times d_k \times s \times \text{bytes}
$$

| 模型 | 架构 | L | h_kv | d_k | 4K 时 | 32K 时 |
|:----:|:----:|:-:|:----:|:---:|:----:|:-----:|
| LLaMA-7B | MHA | 32 | 32 | 128 | 2.1 GB | 16.8 GB |
| LLaMA-70B | GQA | 80 | 8 | 128 | 1.3 GB | 10.5 GB |
| Qwen2.5-72B | GQA | 80 | 8 | 128 | 1.3 GB | 10.5 GB |
| DeepSeek-V2 | MLA | 60 | 1 latent | — | **~0.3 GB** | **~2.4 GB** |

### 9.8.3 推理总显存速算

$$
\text{Total Inference Memory} = \underbrace{N \times \text{bytes}}_{\text{权重}} + \underbrace{B \times 2 \times L \times h_{\text{kv}} \times d_k \times s \times \text{bytes}}_{\text{Batch Size B 的 KV Cache}}
$$

**工程速算**：

| 场景 | 7B BF16 | 7B INT4 | 70B BF16 | 70B INT4 |
|:----|:-------:|:-------:|:--------:|:--------:|
| 单请求 4K | 14 + 2 = **16 GB** | 3.5 + 2 = **5.5 GB** | 140 + 1.3 = **141 GB** | 35 + 1.3 = **36 GB** |
| 4 请求 4K | 14 + 8 = **22 GB** | 3.5 + 8 = **11.5 GB** | 140 + 5.2 = **145 GB** | 35 + 5.2 = **40 GB** |
| 单请求 32K | 14 + 17 = **31 GB** | 3.5 + 17 = **20.5 GB** | 140 + 10.5 = **150 GB** | 35 + 10.5 = **45 GB** |

**关键结论**：长上下文 + 大 batch 下，KV Cache 是决定部署成本的**首要因素**。MLA 在这场景下优势巨大。

---

## 参考来源

- [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135) — Dao et al., NeurIPS 2022. [§9.3.1]
- [FlashAttention-2](https://arxiv.org/abs/2307.08691) — Dao, 2023. [§9.3.1]
- [Medusa: Simple LLM Inference Acceleration Framework](https://arxiv.org/abs/2401.10774) — Cai et al., 2024. [§9.3.2 Medusa]
- [Eagle: Speculative Decoding with Feature-Level Drafting](https://arxiv.org/abs/2401.15077) — Li et al., 2024. [§9.3.2 Eagle]
- [Eagle3: Feature-Drafting for Efficient Inference](https://arxiv.org/abs/2503.01840) — Li et al., 2025. [§9.3.2 Eagle3]
- [DFlash: Efficient Draft Model for Speculative Decoding](https://arxiv.org/abs/2602.06036) — 2025. [§9.3.2 DFlash]
- [DeepSpec: Full-stack Codebase for Speculative Decoding](https://github.com/deepseek-ai/DeepSpec) — DeepSeek, 2025. [§9.3.2 DSpark, §9.7.4]
- [Self-Speculative Decoding via Early Exit](https://arxiv.org/abs/2307.14111) — Zhang et al., 2023. [§9.3.2]
- [GPTQ: Accurate Post-Training Quantization](https://arxiv.org/abs/2210.17323) — Frantar et al., ICLR 2023. [§9.4.3 GPTQ]
- [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978) — Lin et al., MLSys 2024. [§9.4.3 AWQ]
- [SmoothQuant: Accurate and Efficient Post-Training Quantization](https://arxiv.org/abs/2211.10438) — Xiao & Lin, ICML 2023. [§9.4.3 SmoothQuant]
- [DeepSeek-V4 Technical Report](https://arxiv.org/abs/2606.19348) — DeepSeek-AI, 2025. [§9.4.3 FP4+FP8, §9.5.3 CSA+HCA]
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245) — Ainslie et al., EMNLP 2023. [§9.5.1]
- [Fast Transformer Decoding: One Write-Head is All You Need (MQA)](https://arxiv.org/abs/1911.02150) — Shazeer, 2019. [§9.5.1]
- [DeepSeek-V2: Multi-Head Latent Attention](https://arxiv.org/abs/2405.04434) — DeepSeek-AI, 2024. [§9.5.2 MLA]
- [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — Kwon et al., SOSP 2023. [§9.7.1]
- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) — Zheng et al., 2024. [§9.7.3]
- [YaRN: Efficient Context Window Extension of LLMs](https://arxiv.org/abs/2309.00071) — Peng et al., 2023. [§9.6.1]
- [StreamingLLM: Efficient Streaming Language Models](https://arxiv.org/abs/2309.17453) — Xiao et al., 2023. [§9.6.2]
- [H2O: Heavy-Hitter Oracle for Efficient Generative Inference](https://arxiv.org/abs/2306.14048) — Zhang et al., 2023. [§9.6.2]
- [SnapKV: LLM Knows What You are Looking For](https://arxiv.org/abs/2404.14469) — Li et al., 2024. [§9.6.2]
- [Efficient Large-Scale Language Model Training on GPU Clusters](https://arxiv.org/abs/2104.04473) — Narayanan et al., SC 2021. [§9.8]
