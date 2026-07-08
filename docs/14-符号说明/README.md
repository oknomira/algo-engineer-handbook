# 14 常用符号说明

> 本文档汇总手册各章节使用的数学符号，按类别整理。每个符号标注**含义**、**典型公式**及**出现的章节**，方便对照查阅。

---

## 14.1 线性代数与矩阵符号

| 符号 | 含义 | 典型公式 | 章节 |
|------|------|---------|------|
| $Q, K, V$ | Query / Key / Value 矩阵 | $\text{Attention}(Q,K,V)$ | §2.2, §11.1 |
| $W^Q, W^K, W^V$ | Q / K / V 的投影矩阵 | $\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$ | §2.2.4, §11.1.2 |
| $W^O$ | Multi-Head 输出投影矩阵 | $\text{MHA} = \text{Concat}(\text{head}_1,\ldots,\text{head}_h) W^O$ | §2.2.4 |
| $W_1, W_2$ | FFN 的两个线性层 | $\text{FFN}(x) = W_2 \cdot \text{ReLU}(W_1 x)$ | §2.4 |
| $W_{\text{gate}}$ | SwiGLU 门控投影 | $\text{SwiGLU}(x) = W_2 \cdot (\text{SiLU}(W_{\text{gate}}x) \odot W_1x)$ | §2.4.6, §11.3.3 |
| $A, B$ | LoRA 低秩分解矩阵 | $W' = W + \frac{\alpha}{r} BA$ | §5.3, §5.4 |
| $\odot$ | 逐元素乘法（Hadamard 积） | $x \odot y$ | §2.4.6, §11.3.3 |
| $\otimes$ | 外积 / Kronecker 积 | $u \otimes v$ | §1.1 |
| $\cdot$ | 点积 / 矩阵乘法 | $Q \cdot K^T$ | §2.2.2 |
| $\|x\|$ | 向量范数 | $\|x\|_2$ | §1.1 |

## 14.2 维度与规模符号

| 符号 | 含义 | 典型取值（LLaMA-7B） | 章节 |
|------|------|---------------------|------|
| $d$ | 模型隐藏维度 | 4096 | §2.2.4 |
| $d_k$ | 每个 Attention 头的 Key/Query 维度 | 128 | §2.2.2 |
| $d_v$ | 每个 Attention 头的 Value 维度 | 128 | §2.2.2 |
| $d_{\text{ff}}$ | FFN 中间层维度 | ~11008 (≈2.7d) | §2.4.6, §11.3.3 |
| $h$ | 注意力头数 | 32 | §2.2.4 |
| $n$ | 序列长度 | 可变 | §2.2.2 |
| $m$ | Key/Value 序列长度（Cross-Attention） | 可变 | §2.2.2 |
| $B$ | Batch size | 可变 | §3.5, §8.2 |
| $N$ | 层数 | 32 | §2.1.3 |
| $V$ | 词表大小 | ~32K–128K | §3.4 |

## 14.3 Attention 机制符号

| 符号 | 含义 | 公式 | 章节 |
|------|------|------|------|
| $\text{softmax}$ | Softmax 归一化函数 | $\text{softmax}(z_i) = e^{z_i}/\sum_j e^{z_j}$ | §1.5.2, §2.2.2 |
| $\sqrt{d_k}$ | Attention 缩放因子 | $\frac{QK^T}{\sqrt{d_k}}$ | §2.2.2, §11.1.1 |
| $\text{MHA}$ | Multi-Head Attention | 见 §2.2.4 | §2.2.4 |
| $\text{MQA}$ | Multi-Query Attention | K, V 共享 1 个头 | §2.2.5 |
| $\text{GQA}$ | Grouped-Query Attention | K, V 按组共享 | §2.2.5 |
| $\text{MLA}$ | Multi-Head Latent Attention | KV 压缩到低维 latent | §2.2.6 |
| $\text{CSA}$ | Compressed Shared Attention | DeepSeek-V4 混合注意力 | §2.2.9 |
| $\text{HCA}$ | Head-specific Compressed Attention | DeepSeek-V4 混合注意力 | §2.2.9 |
| $\text{mask}$ | Causal Mask 矩阵 | $\text{mask}_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j \gt i \end{cases}$ | §2.2.3 |

## 14.4 位置编码符号

| 符号 | 含义 | 典型值/公式 | 章节 |
|------|------|-----------|------|
| $\theta_i$ | RoPE 第 $i$ 维的旋转频率 | $\theta_i = \text{base}^{-2i/d}$ | §2.3.2, §11.2.1 |
| $\text{RoPE}$ | Rotary Position Embedding | 复数旋转 $x \cdot e^{im\theta}$ | §2.3.2 |
| $\text{ALiBi}$ | Attention with Linear Biases | $\text{bias}_{ij} = -m \cdot \lvert i-j \rvert$ | §2.3.3 |
| $m, n$ | Token 位置索引 | $m, n \in [0, \text{seq\_len})$ | §2.3.2 |
| $\text{NTK-aware}$ | NTK-aware RoPE 外推 | $\text{base}' = \text{base} \cdot \alpha^{d/(d-2)}$ | §11.2.2 |
| $\text{YaRN}$ | Yet another RoPE extensioN | NTK + 温度缩放 | §11.2.2 |

## 14.5 损失函数符号

| 符号 | 含义 | 公式 | 章节 |
|------|------|------|------|
| $\mathcal{L}$ | 损失函数（通用） | — | §11.5 |
| $\mathcal{L}_{\text{NTP}}$ | Next-Token Prediction 损失 | $-\frac{1}{N}\sum \log P(x_i \mid x_{\lt i})$ | §11.5.1, §11.5.3 |
| $\mathcal{L}_{\text{PPO}}$ | PPO 强化学习损失 | — | §7.3, §11.5.3 |
| $\mathcal{L}_{\text{DPO}}$ | Direct Preference Optimization 损失 | — | §7.4, §11.5.3 |
| $\mathcal{L}_{\text{GRPO}}$ | Group Relative Policy Optimization | — | §7.5, §11.5.3 |
| $\mathcal{L}_{\text{InfoNCE}}$ | InfoNCE 对比损失 | $-\log\frac{\exp(\text{sim}(q,k_+)/\tau)}{\sum\exp}$ | §11.5.4 |
| $\mathcal{L}_{\text{KD}}$ | Knowledge Distillation 损失 | — | §11.5.3 |
| $D_{\text{KL}}(P \| Q)$ | KL 散度 | $\sum P \log P/Q$ | §1.2.3, §11.5.2 |
| $\text{PPL}$ | Perplexity（困惑度） | $\exp(\mathcal{L}_{\text{NTP}})$ | §1.2.2, §3.1 |

## 14.6 优化与训练符号

| 符号 | 含义 | 典型值 | 章节 |
|------|------|--------|------|
| $\alpha$ | 学习率 / LoRA 缩放因子 | 可变 | §3.5.1, §5.3.4 |
| $\beta$ | Adam 动量参数 / KL 惩罚系数 | $\beta_1=0.9, \beta_2=0.999$ | §1.4.1, §7.3 |
| $\gamma$ | RMSNorm / LayerNorm 缩放参数 | — | §11.3.1 |
| $\epsilon$ | 数值稳定小量 | $10^{-5}$–$10^{-8}$ | §11.3.1 |
| $\tau$ | 温度参数（InfoNCE / 采样） | 0.07（对比学习） | §9.1.4, §11.5.4 |
| $\lambda$ | 正则化系数 / 混合权重 | 可变 | §4.4.1 |
| $\eta$ | 学习率（另一种记法） | 可变 | §1.4.1 |

## 14.7 概率与分布符号

| 符号 | 含义 | 章节 |
|------|------|------|
| $\mathcal{N}(\mu, \sigma^2)$ | 正态分布 | §1.2.1 |
| $\sigma(x)$ | Sigmoid 函数 | §1.2.1, §11.3.3 |
| $\mu$ | 均值 | §1.2.1, §11.3.1 |
| $\sigma^2$ | 方差 | §1.2.1, §11.3.1 |
| $P(x)$ | 概率 / 概率分布 | §1.2, §11.4.2 |
| $\mathbb{E}[X]$ | 期望 | §1.2.4 |
| $\text{Var}(X)$ | 方差 | §2.2.2 |
| $\mathbb{R}$ | 实数集 | §1.1 |
| $\mathbb{R}^{n \times m}$ | $n \times m$ 实矩阵空间 | §1.1 |

## 14.8 PEFT 与 LoRA 符号

| 符号 | 含义 | 章节 |
|------|------|------|
| $r$ | LoRA 秩（rank） | §5.3.4, §5.3.5 |
| $\alpha$ | LoRA 缩放因子 | §5.3.4 |
| $A \in \mathbb{R}^{d \times r}$ | LoRA 低秩矩阵 A | §5.3 |
| $B \in \mathbb{R}^{r \times d}$ | LoRA 低秩矩阵 B | §5.3 |
| $\Delta W$ | 权重增量 | §5.3 |
| $\text{DoRA}$ | Weight-Decomposed LoRA | §5.4.2 |
| $\text{QLoRA}$ | Quantized LoRA（NF4 + 双重量化） | §5.4.1 |
| $\text{PiSSA}$ | 主奇异值初始化 LoRA | §5.4.4 |

## 14.9 激活函数符号

| 符号 | 公式 | 章节 |
|------|------|------|
| $\text{ReLU}(x)$ | $\max(0, x)$ | §2.4.3 |
| $\text{GELU}(x)$ | $x \cdot \Phi(x)$ | §2.4.4 |
| $\text{SiLU}(x)$ / $\text{Swish}(x)$ | $x \cdot \sigma(x)$ | §2.4.5 |
| $\text{SwiGLU}(x)$ | $W_2 \cdot (\text{SiLU}(W_{\text{gate}}x) \odot W_1x)$ | §2.4.6, §11.3.3 |

## 14.10 分词与序列符号

| 符号 | 含义 | 章节 |
|------|------|------|
| $\text{BPE}$ | Byte-Pair Encoding | §3.4, §11.4.1 |
| $x_{\lt i}$ | 第 $i$ 个位置之前的所有 token | §11.5.1 |
| $\text{</w>}$ | BPE 词尾标记 | §11.4.1 |
| $\text{EOS}$ | 序列结束标记 | §9.1 |

## 14.11 分布式训练符号

| 符号 | 含义 | 章节 |
|------|------|------|
| $\text{DP}$ | Data Parallelism | §8.2 |
| $\text{TP}$ | Tensor Parallelism | §8.4 |
| $\text{PP}$ | Pipeline Parallelism | §8.5 |
| $\text{SP}$ | Sequence Parallelism | §8.6 |
| $\text{EP}$ | Expert Parallelism | §8.8 |
| $\text{ZeRO}$ | Zero Redundancy Optimizer（1/2/3 阶段） | §8.3 |
| $\text{FSDP}$ | Fully Sharded Data Parallel | §8.7 |

---

> **使用建议**：阅读正文时遇到不熟悉的符号，可回查本章对应条目；写作或推导时，请优先使用本章列出的标准记法以保持全书一致。
