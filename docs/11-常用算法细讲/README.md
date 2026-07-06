# 常用算法细讲

> 本章深入解析 LLM 中底层但关键的算法细节。每个模块提供：原理公式 + 代码实现（或伪码）+ 工程选择指南。适合作为日常查阅的"深度技术笔记"。

---

## 11.1 Attention 机制深度解析

### 11.1.1 Scaled Dot-Product Attention

**公式**：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

**代码实现**——最精简版（10 行 PyTorch）：

```python
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    # Q, K, V: (batch, heads, seq_len, d_k)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (K.size(-1) ** 0.5)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    attn_weights = F.softmax(scores, dim=-1)
    return torch.matmul(attn_weights, V), attn_weights
```

**梯度关键性质**（用于 debug Attention 梯度问题）：

Softmax 输出的 Jacobian 矩阵：

$$
\frac{\partial p_j}{\partial z_i} = p_j (\delta_{ij} - p_i)
$$

这意味着：
- 当 $p_i$ 接近 0 或 1 时（注意力分布极端），梯度会消失或爆炸
- 这就是为什么需要 $\sqrt{d_k}$ 缩放——防止 softmax 进入极值区域
- **也解释了 Attention 数值不稳定的根源**：一个头的注意力全部集中到一个 token 时，梯度对其他 token 的区分度丧失

### 11.1.2 Multi-Head Attention（完整实现 ~30 行）

```python
class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.W_q = torch.nn.Linear(d_model, d_model)
        self.W_k = torch.nn.Linear(d_model, d_model)
        self.W_v = torch.nn.Linear(d_model, d_model)
        self.W_o = torch.nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        # Linear projections + reshape to (B, heads, T, d_k)
        Q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        out, _ = scaled_dot_product_attention(Q, K, V, mask)
        # Concatenate heads: (B, heads, T, d_k) -> (B, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.W_o(out)
```

**GQA / MQA 只需改动一个维度**：将 K, V 的 $n_{\text{heads}}$ 替换为 $n_{\text{kv heads}}$，然后在 attention 计算前广播到所有 query heads。

### 11.1.3 FlashAttention 原理与伪码

FlashAttention 的核心创新是 **Tiling**——将 $QK^T$ 分块计算，不让完整矩阵写回 HBM。

**伪码**（一个 block 的内循环）：

```
for block_q in range(0, T, B_r):
    for block_k in range(0, T, B_c):
        # 从 HBM 加载一个 Q 块和一个 K 块到 SRAM
        Q_block = load_Q(block_q)       # B_r x d_k
        K_block = load_K(block_k)       # B_c x d_k
        V_block = load_V(block_k)       # B_c x d_v

        # 在 SRAM 中计算部分分数
        S_block = Q_block @ K_block.T   # B_r x B_c
        S_block = S_block / sqrt(d_k)

        # 在线 softmax（分块重新缩放）
        m_new = max(m_prev, rowmax(S_block))
        P_block = exp(S_block - m_new)
        l_new = exp(m_prev - m_new) * l_prev + rowsum(P_block)

        # 增量更新输出
        O_block = (l_prev / l_new) * exp(m_prev - m_new) * O_block
                 + (1 / l_new) * P_block @ V_block

        # 写回 HBM（仅保存 O_block + m + l）
        store_O(block_q, O_block)
        store_m(block_q, m_new)
        store_l(block_q, l_new)
```

**关键点**：
- 从不显式构造 $T \times T$ 的注意力矩阵（显存 $O(T^2)$ → $O(B_r \cdot B_c)$）
- "Online Softmax" 算法允许分块计算——每处理一个 K 块，对 $m$ 和 $l$ 做 rescale
- Recomputation：backward 时不保存中间注意力矩阵，而是重算——用计算换显存

### 11.1.4 PagedAttention 原理

vLLM 的 PagedAttention 的核心数据结构：

```python
# 逻辑 KV Block（每个请求维护）
class LogicalBlock:
    def __init__(self, num_physical_blocks):
        self.block_table = []  # 逻辑 block -> 物理 block 的映射表

# 物理 KV Block（全局共享）
class PhysicalBlock:
    def __init__(self, num_layers, num_kv_heads, block_size, dtype):
        # block_size 通常为 16 或 32 个 token
        size = num_layers * num_kv_heads * block_size * dtype_size
        self.kv_cache = torch.empty(size)  # 物理内存中预分配一块区域

# Memory Manager（类似 OS 的内存管理）
class BlockManager:
    def __init__(self, total_blocks):
        self.free_blocks = list(range(total_blocks))
        self.ref_counts = defaultdict(int)  # copy-on-write 支持

    def alloc(self, num_blocks):
        for _ in range(num_blocks):
            block = self.free_blocks.pop()
            self.ref_counts[block] = 1
            yield block

    def free(self, block):
        self.ref_counts[block] -= 1
        if self.ref_counts[block] == 0:
            self.free_blocks.append(block)
```

**为什么加速**：传统 Static Batching 中，每个请求预分配最大长度的 KV Cache，无论实际生成多长；PagedAttention 按需分配物理块，**消除了 internal fragmentation**，同时支持 block-level 的 prefix 共享。

---

## 11.2 位置编码算法

### 11.2.1 RoPE 数学与实现

**公式**——
复数形式：
$$
f_q(x_m, m) = (x_m) \cdot e^{im\theta}
$$

矩阵形式（等价，但更直观用于实现）：

$$
R_{\Theta, m} \cdot x = \begin{pmatrix}
\cos m\theta_0 & -\sin m\theta_0 & 0 & \cdots \\
\sin m\theta_0 & \cos m\theta_0 & 0 & \cdots \\
0 & 0 & \cos m\theta_1 & -\sin m\theta_1 \\
0 & 0 & \sin m\theta_1 & \cos m\theta_1 \\
\vdots & \vdots & \vdots & \ddots
\end{pmatrix}
\begin{pmatrix}
x_0 \\ x_1 \\ x_2 \\ x_3 \\ \vdots
\end{pmatrix}
$$

其中 $\theta_i = \text{base}^{-2i/d}$，$m$ 是位置。

**代码实现**（~15 行 torch）：

```python
def precompute_freqs_cis(dim, max_position, theta=10000.0):
    # 计算每个维度的 θ_i
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)] / dim))
    # 计算每个位置的 mθ_i
    t = torch.arange(max_position)
    freqs = torch.outer(t, freqs)          # (max_pos, dim/2)
    return torch.polar(torch.ones_like(freqs), freqs)  # e^{imθ}

def apply_rotary_emb(xq, xk, freqs_cis):
    # xq, xk: (batch, heads, seq_len, dim)
    # 将 xq, xk 视为复数：将最后一维两两分组为 (real, imag)
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    # 复数乘法即旋转
    # freqs_cis: (seq_len, dim/2) -> (1, 1, seq_len, dim/2)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)
```

**不使用复数的等价实现**（适合需要在计算图中修改旋转角的场景）：

```python
def apply_rotary_emb_simple(xq, xk, sin, cos):
    xq_rot = xq.clone()
    return xq * cos + rotate_half(xq) * sin
```

**核心推导——为什么 RoPE 天然编码相对位置**：

用复数表示，位置 $m$ 的 token 被编码为 $x_m \\cdot e^{im\\theta}$，位置 $n$ 的 token 为 $x_n \\cdot e^{in\\theta}$。两者的内积（即 Attention 分数）为：

$$(x_m e^{im\\theta})^T (x_n e^{in\\theta}) = x_m^T x_n \\cdot e^{i(m-n)\\theta}$$

关键性质：内积**只依赖于相对位置** $(m-n)$，与绝对位置 $m, n$ 无关。这赋予 RoPE 天然的平移不变性——两个 token 的交互强度只取决于它们之间的距离，不取决于它们在序列中的绝对位置。这是 RoPE 优于绝对位置编码和 ALiBi 的数学基础。

在实际实现中，复数乘法 $x \\cdot e^{im\\theta}$ 等价于 2D 平面上的旋转。将 $d$ 维向量 $x$ 按相邻两维分组为 $d/2$ 个 2D 向量，每组独立旋转 $m\\theta_i$ 角度：

$$\\begin{pmatrix} x_{2i} \\\\ x_{2i+1} \\end{pmatrix} \\rightarrow \\begin{pmatrix} \\cos(m\\theta_i) & -\\sin(m\\theta_i) \\\\ \\sin(m\\theta_i) & \\cos(m\\theta_i) \\end{pmatrix} \\begin{pmatrix} x_{2i} \\\\ x_{2i+1} \\end{pmatrix}$$

不同维度的旋转频率 $\\theta_i$ 呈几何级数递减——低维度旋转快（编码短程位置），高维度旋转慢（编码长程位置）。

### 11.2.2 RoPE 外推方法对比

当推理位置超过训练位置时，RoPE 需要外推：

| 方法 | 公式 | 核心思路 |
|:----:|------|---------|
| **PI** | $\text{freqs}'_i = \text{freqs}_i / \alpha$ | 将位置 $m$ 的旋转频率缩放到 $m/\alpha$ |
| **NTK-aware** | $\text{base}' = \text{base} \cdot \alpha^{\frac{d}{d-2}}$ | 改变基频，保持高频分辨率 |
| **YaRN** | NTK + 注意力温度 $\sqrt{\alpha}$ 缩放 | 两者结合 |
| **Dynamic NTK** | $\theta_i = \text{base}^{-2i/d} \cdot \alpha^{2i/(d-2)}$ | 动态缩放，每个维度不一样 |

**PyTorch 实现——NTK-aware RoPE**：

```python
def precompute_ntk_freqs(dim, max_position, base=10000.0, scale=2.0):
    # scale = 当前推理长度 / 训练长度
    base = base * scale ** (dim / (dim - 2))
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2) / dim))
    t = torch.arange(max_position)
    return torch.outer(t, freqs)
```

**经验选择**：
- **LLaMA 3**：NTK-aware + 少量长上下文 CPT
- **Qwen2.5**：使用 Dynamic NTK + 额外的 log-scale 改进
- **DeepSeek-V3**：使用 YaRN 变体 + 长上下文 CPT

---

## 11.3 归一化与激活函数

### 11.3.1 LayerNorm vs RMSNorm

**LayerNorm**：

$$
\text{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta
$$

**RMSNorm**（Zhang & Sennrich, NeurIPS 2019）：

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\text{mean}(x^2) + \epsilon}} \odot \gamma
$$

**代码对比**：

```python
import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps) * self.gamma + self.beta

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # 注意：没有 mean centering，也没有 beta
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x / rms * self.gamma
```

**为什么去掉 mean centering 不影响效果**？

- Transformer 中，每个 Sublayer 的输入经过 Residual Connection 后已经是"有偏"的
- $x + \text{Sublayer}(x)$ 中，$\text{Sublayer}(x)$ 的输出偏置在残差路径上会被 $x$ 的偏置掩盖
- 去掉 mean 约节省 5-10% 的 Norm 计算量（累加求和变少）

### 11.3.2 Pre-LN vs Post-LN vs Sandwich

```
Post-LN（原版 Transformer）：  LN(x + Sublayer(x))   ❌ 梯度不稳
Pre-LN（现代标准）：            x + Sublayer(LN(x))    ✅ 训练稳定
Sandwich Norm（部分工作）：     x + Sublayer(LN1(x))  然后在 Sublayer 输出后再 LN2
```

**为什么 Pre-LN 更稳定**？因为残差路径 $x$ 始终不受 Norm 缩放，梯度可以自由流经残差路径，避免深层网络 gradient vanishing。

### 11.3.3 SwiGLU 解剖

**SwiGLU 公式**：

$$
\text{SwiGLU}(x) = (\text{Swish}(xW_{\text{gate}}) \odot xW_1) \cdot W_2
$$

其中 $\text{Swish}(x) = x \cdot \sigma(x)$（或 $\text{Swish}_\beta(x) = x \cdot \sigma(\beta x)$）。

**为什么多一个矩阵却更好**？

- SwiGLU 本质是**门控机制**——$W_{\text{gate}}$ 控制 $W_1$ 的"信息流量"
- 对比 ReLU：$\text{ReLU}(xW_1)$ 的"门控"是二元的（>0 开，≤0 关）；Swish 是**软门控**（gradient 连续、非零的负值区）
- LLaMA 通过减小中间维度补偿参数量：$d_{\text{ff}} \approx 2.7d$（而非标准 FFN 的 $4d$）

**工程选择指南**（各模型使用的激活函数）：

| 模型 | FFN 类型 | 中间维度 |
|:----|:--------|:--------:|
| GPT-2 | GELU | $4d$ |
| LLaMA 1/2/3 | SwiGLU | $\approx 2.7d$ |
| Qwen2.5 | SwiGLU | $\approx 2.7d$ |
| DeepSeek-V3 | SwiGLU | $\approx 2.7d$ |
| PaLM | SwiGLU | $4d$ |
| Gemma | GeGLU | $4d$ |

---

## 11.4 分词算法

### 11.4.1 BPE（Byte Pair Encoding）

BPE 的核心是反复合并最频繁的字符对。

**简化实现**（~25 行）：

```python
def bpe_learn(corpus, num_merges):
    # 初始化：每个字符作为独立 token
    tokens = {char: corpus.count(char) for char in set(corpus)}
    pairs = {}  # (a, b) -> count

    # 统计邻接对
    def get_pairs(words):
        pairs = {}
        for word in words:
            symbols = list(word) + ['</w>']
            for a, b in zip(symbols, symbols[1:]):
                pairs[(a, b)] = pairs.get((a, b), 0) + 1
        return pairs

    merges = []
    for _ in range(num_merges):
        pairs = get_pairs([w for w in corpus])
        if not pairs:
            break
        # 找到最频繁的 pair
        best_pair = max(pairs, key=pairs.get)
        merges.append(best_pair)
        # 合并该 pair 到词表
        new_token = ''.join(best_pair)
        tokens[new_token] = pairs[best_pair]
    return merges

# 示例：['l o w e r', 'l o w', 'n e w e s t']
# 最频繁 pair: ('e', 's') -> 合并为 'es'
# 下一轮: ('es', 't') -> 合并为 'est'
# ...
```

**tiktoken（OpenAI 的 BPE 实现）**的核心优化：
- 使用正则表达式预分割文本（GPT-4 的词表包含约 100K 个 token）
- 使用 **`regex` 模式**处理特殊字符和空格边界
- 合并规则表以数字 ID 形式编码，编码/解码速度极快

### 11.4.2 Unigram LM

Unigram 基于概率模型：给定一个 token 序列 $x = (x_1, ..., x_M)$，其概率为：

$$
P(x) = \prod_{i=1}^M P(x_i)
$$

**学习算法**（EM 迭代）：

1. **初始化**：从 BPE 或所有子词组合构建一个大词表
2. **E-step**：使用 Viterbi 算法找到每个词的最佳分词路径
3. **M-step**：根据路径中的 token 频率重新计算 $P(x_i)$
4. **Prune**：删除概率最低的 token，压缩词表
5. 重复 2-4 直到词表达到目标大小

**与 BPE 的对比**：

| 特性 | BPE | Unigram |
|:----|:---|:--------|
| 目标 | 最小化序列长度 | 最大化序列似然 |
| 分词确定性 | 确定 | 概率（可以采样多种分词） |
| Subword Regularization | 不支持 | 原生支持，训练时可采样不同分词 |
| OOV（未登录词）处理 | 回退到字符 | 回退到字符 |
| 代表实现 | GPT 系列、tiktoken | SentencePiece、ALBERT |

---

## 11.5 损失函数深度解析

### 11.5.1 Cross-Entropy 在 LLM 中的多种形式

**标准 Causal LM 的交叉熵损失**：

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^N \log P(x_i | x_{\lt i})$$

PyTorch 实现中的正确姿势：

```python
def causal_lm_loss(logits, labels, ignore_index=-100):
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=ignore_index,
    )
    return loss
```

**数值稳定性——logsumexp 技巧**：

Cross-entropy 内部计算 softmax + log：$\\log(\\sum_j e^{z_j}) - z_k$。当 $z_j$ 中的最大值很大时（如 80+），$\\sum e^{z_j}$ 会溢出 FP16。标准实现中通过减去最大值来稳定：

$$\\text{logsumexp}(z) = \\max(z) + \\log\\left(\\sum_j e^{z_j - \\max(z)}\\right)$$

PyTorch 的 `F.cross_entropy` 内部已实现此技巧，但自定义 loss 时需要注意。在混合精度训练中，logits 可能已经是 FP16——**建议在交叉熵前将 logits 转为 FP32**，避免 FP16 的 $\\exp$ 溢出：

```python
loss = F.cross_entropy(logits.float(), labels, ignore_index=-100)
```

**为什么需要 `ignore_index=-100`**？在 packing 训练（多个序列拼成一条）时，不同序列的边界处 loss 应被 mask 掉。默认 `ignore_index=-100` 是 PyTorch 的约定。

### 11.5.2 KL 散度家族

| 变体 | 公式 | 特性 |
|:----|------|:----|
| **Forward KL** $D_{\text{KL}}(P \| Q)$ | $\sum P \log P/Q$ | mode-covering（Q 覆盖 P 的所有模式） |
| **Reverse KL** $D_{\text{KL}}(Q \| P)$ | $\sum Q \log Q/P$ | mode-seeking（Q 集中在 P 的主模式） |
| **JS 散度** | $(D_{\text{KL}}(P\|M) + D_{\text{KL}}(Q\|M))/2$ | 对称有界 $\in [0, \log 2]$ |
| **$\alpha$-divergence** | $\frac{1}{\alpha(1-\alpha)} \sum P^\alpha Q^{1-\alpha}$ | 泛化形式，Forward / Reverse / JS 是特例 |

**Forward KL vs Reverse KL 在 LLM 中的意义**：

- **蒸馏**中使用 Forward KL：学生 $Q$ 必须覆盖教师 $P$ 的所有模式——鼓励学生输出多样
- **RLHF 的 KL 惩罚**中实质是 Reverse KL：$\beta \cdot D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$——惩罚策略远离参考策略的方向，但允许策略在参考策略的高概率区域集中
- 这就是为什么 DPO/PPO 的 KL 项是 **Reverse** 形式（与参考策略比较，而非与策略比较）

### 11.5.3 各阶段损失函数组成一览

| 阶段 | 损失组成 | 各成分 |
|:----|:--------|:------|
| **Pretrain** | $\mathcal{L}_{\text{NTP}}$ | CE Loss on 全部 tokens |
| **CPT** | $\mathcal{L}_{\text{NTP}} + \alpha \mathcal{L}_{\text{EWC}}$ | 加 EWC 正则或蒸馏约束 |
| **SFT** | $\mathcal{L}_{\text{NTP}}$ | CE Loss，只对有答案的 response 部分（pad 部分 ignore） |
| **RLHF（PPO）** | $\mathcal{L}_{\text{PPO}} - \beta \cdot D_{\text{KL}} + \mathcal{L}_{\text{pretrain}}$ | PPO 目标 + KL 惩罚 + 保留的 NTP loss |
| **DPO** | $\mathcal{L}_{\text{DPO}}$ | 偏好损失（隐式包含 KL 项） |
| **GRPO** | $\mathcal{L}_{\text{GRPO}} - \beta \cdot D_{\text{KL}}$ | 组内 Advantage + KL 惩罚，无 critic |
| **蒸馏** | $\alpha \cdot \mathcal{L}_{\text{NTP}} + (1-\alpha) \cdot \mathcal{L}_{\text{KD}}$ | CE + KL(教师 \| 学生) |

### 11.5.4 对比学习（Contrastive Learning）

对比学习（Contrastive Learning）的核心思想是**拉近正样本对、推开负样本对**，在嵌入空间中学到有区分力的表示。它广泛应用于多模态对齐（CLIP）、句子嵌入（SimCSE）、Reward Model 训练以及自监督表示学习。本节系统梳理 InfoNCE 损失的数学原理、温度参数效应、与 DPO 的深层联系，以及对比学习与交叉熵的对比。

#### 11.5.4.1 InfoNCE 损失：公式、推导与温度效应

**InfoNCE**（Information Noise-Contrastive Estimation）由 van den Oord 等人在 CPC（Contrastive Predictive Coding, 2018）中提出，是目前使用最广泛的对比损失。

**标准形式**：给定一个 query $q$、一个正样本 $k_+$ 和 $N-1$ 个负样本 $\\{k_i^-\\}_{i=1}^{N-1}$，InfoNCE 损失为：

$$
\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\text{sim}(q, k_+) / \tau)}{\exp(\text{sim}(q, k_+) / \tau) + \sum_{i=1}^{N-1} \exp(\text{sim}(q, k_i^-) / \tau)}
$$

其中 $\text{sim}(\cdot, \cdot)$ 是相似度函数（通常为余弦相似度 $\frac{q \cdot k}{\|q\|\|k\|}$），$\tau$ 是温度超参数。

**信息论推导**：InfoNCE 是互信息（Mutual Information）的一个变分下界。CPC 论文证明：

$$
I(x; c) \ge \log N - \mathcal{L}_{\text{InfoNCE}}
$$

其中 $I(x; c)$ 是上下文 $c$ 与未来观测 $x$ 的互信息。因此**最小化 InfoNCE 等价于最大化互信息的下界**——强制编码器捕捉正样本对之间的共享信息。

**PyTorch 实现**（经典 InfoNCE，batch 内负采样）：

```python
import torch
import torch.nn.functional as F

def info_nce_loss(features, temperature=0.07):
    """
    features: (2*B, D) — 前 B 个是 query，后 B 个是 key（同一 batch 的两种增广）
    返回: InfoNCE 损失
    """
    B = features.shape[0] // 2
    # 归一化到单位超球面
    features = F.normalize(features, dim=-1)
    
    # 相似度矩阵 (2B, 2B)
    sim = features @ features.T / temperature
    
    # 正样本：对 i 和 i+B 互相为正对
    labels = torch.arange(B, device=features.device)
    labels = torch.cat([labels + B, labels])  # (2B,)
    
    # 构造 mask：自己不能和自己配对
    mask = torch.eye(2*B, device=features.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, float('-inf'))
    
    loss = F.cross_entropy(sim, labels)
    return loss
```

**温度参数 $\tau$ 的数学效应**：

温度 $\tau$ 是 InfoNCE 中最关键的工程参数。将相似度矩阵除以 $\tau$ 后送入 softmax，相当于控制 softmax 分布的"尖锐度"：

- **$\tau \to 0$（低温）**：softmax 趋于 argmax，梯度集中在最近的几个负样本（hard negatives），训练信号强但噪声大，**容易导致训练崩溃**——模型将所有样本推向同一点（uniformity 丧失）
- **$\tau \to \infty$（高温）**：softmax 趋于均匀分布，所有负样本权重相近，梯度平坦——**学不到有用的表示**
- **经验最优**：$\tau \in [0.05, 0.1]$ 通常最佳（CLIP 用 $\tau=0.07$，SimCSE 用 $\tau=0.05$）

**为什么需要温度**？Wang & Isola（ICML 2020）从"Alignment and Uniformity"的角度给出了理论解释：对比损失的渐近行为可分解为两项：

1. **Alignment**（对齐）：正样本对的嵌入距离——与 $\tau$ 无关
2. **Uniformity**（均匀性）：所有样本在超球面上的分布均匀程度——$\tau$ 越大，均匀性惩罚越弱

合适的 $\tau$ 平衡了两者：$\tau$ 太小 → uniformity 惩罚过强 → 梯度爆炸；$\tau$ 太大 → alignment 主导 → 所有样本坍缩到一点。

**CLIP 的对称 InfoNCE**：CLIP（Radford et al., 2021）使用对称版本——同时计算 image→text 和 text→image 两个方向的 InfoNCE，取平均：

$$
\mathcal{L}_{\text{CLIP}} = \frac{1}{2}\left(\mathcal{L}_{\text{I→T}} + \mathcal{L}_{\text{T→I}}\right)
$$

在一个 batch 的 $B$ 个 (image, text) 对中，对角元素为正对（$B$ 个），其余 $B(B-1)$ 个为负对——**batch 内的其他样本自动成为负样本**。

#### 11.5.4.2 对比学习在 Reward Model 训练中的应用

RLHF 的标准流程中，Reward Model（RM）是从人类偏好数据训练的。给定 prompt $x$ 和一对 response $(y_w, y_l)$（其中 $y_w \succ y_l$ 表示 $y_w$ 更受偏好），RM 的训练目标基于 **Bradley-Terry（BT）偏好模型**：

$$
P(y_w \succ y_l \mid x) = \frac{\exp(r_\phi(x, y_w))}{\exp(r_\phi(x, y_w)) + \exp(r_\phi(x, y_l))} = \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))
$$

其中 $r_\phi$ 是标量输出的 reward 函数，$\sigma$ 是 sigmoid。

**RM 的损失函数——交叉熵形式的对比损失**：

$$
\mathcal{L}_{\text{RM}} = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\left[\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))\right]
$$

这本质上是**二分类交叉熵**，但在表示层面，它诱导了一个对比结构：

- 正对：$(x, y_w)$ → 高 reward
- 负对：$(x, y_l)$ → 低 reward
- 模型必须学会区分正/负 response 在 reward 空间的距离

**为什么这是对比学习**？将 $r_\phi(x, y)$ 看作网络输出的标量，BT 模型等价于在 reward 空间中最大化正负样本的 margin。与 InfoNCE 的区别在于：

| 维度 | InfoNCE | RM 损失（BT 模型） |
|:----|:--------|:-----------------|
| 正样本数 | 1 个 query 对应 1 个正样本 | 1 个 prompt 对应 1 个 chosen |
| 负样本数 | $N-1$ 个（batch 内） | 1 个 rejected（标准实现） |
| 损失形式 | softmax 交叉熵（多分类） | sigmoid 交叉熵（二分类） |
| 排序粒度 | 区分单个正样本 vs $N-1$ 个负 | 区分 chosen vs rejected |
| 梯度信号 | 所有负样本贡献梯度 | 仅一对 preference 贡献梯度 |

**LLaMA 2 的 RM 实现采用了 margin 增强**：在对比损失中加入 margin $m$：

$$
\mathcal{L}_{\text{RM-margin}} = -\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l) - m)
$$

其中 $m$（如 0.1）要求 chosen 的 reward 至少比 rejected 高 $m$ 才会得到低损失。这等价于在对比学习中引入了"hard negative mining"——rejected 必须被显著推开。

**多轮偏好对比（Multi-turn Preference RM）**：在实际工程中，为提升 RM 的 ranking 质量，每条 prompt 常采样 $K$ 个 response（$K=4$ 或 $K=7$ 常见），构造 $\binom{K}{2}$ 个偏好对。此时 RM 损失变为：

$$
\mathcal{L}_{\text{RM-K}} = -\frac{1}{\binom{K}{2}} \sum_{i \lt j} \log \sigma(r_\phi(x, y_{(i)}) - r_\phi(x, y_{(j)}))
$$

其中 $(i) \lt (j)$ 表示 $y_{(i)}$ 的 rank 高于 $y_{(j)}$。这本质上是一种 **listwise 的对比排序损失**，类似于 LambdaRank 的思想。

#### 11.5.4.3 对比损失与 KL 散度 / DPO 的关系

DPO（Rafailov et al., NeurIPS 2023）的核心洞察是：**Bradley-Terry 偏好模型下的最优策略与 reward 函数之间存在闭式映射**：

$$
r(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

代入 BT 模型后，$Z(x)$ 项在 pairwise 比较中抵消，得到 DPO 损失：

$$
\mathcal{L}_{\text{DPO}} = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]
$$

**DPO 与对比损失的联系**：DPO 的 Implicit Reward $r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ 将 policy 的 log-ratio 作为对比信号——chosen 的 relative log-prob 应高于 rejected。DPO 损失本质上是在 **(policy 对参考策略的 log-ratio) 空间中的对比学习**。

**与 InfoNCE 的数学类比**：

- InfoNCE：$\mathcal{L} = -\log \frac{\exp(s(q, k_+)/\tau)}{\sum_j \exp(s(q, k_j)/\tau)}$
- DPO：$\mathcal{L} = -\log \sigma(\beta \Delta)$，其中 $\Delta = \log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}$

当负样本数 $N \to \infty$ 时，InfoNCE 中的 softmax 分母会"饱和"——大部分负样本的 $\exp$ 值趋于零，只有少数 hard negatives 贡献梯度，此时 InfoNCE 在形式上退化为类似 DPO 的 pairwise 对比。

**KL 散度的角色**：在 DPO 的推导中，Reverse KL 自然出现：

- DPO 的最优解等价于在 KL 约束下最大化 reward 的策略
- KL 惩罚 $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 阻止 policy 偏离参考模型太远
- 这在对比学习的语言中就是"正则化项"——防止对比信号导致表示坍缩

**对比 RM 训练 vs DPO 的统一视角**：

| 方法 | 对比空间 | 正/负样本 | 温度 |
|:----|:--------|:--------|:---:|
| RM (BT) | reward 标量 $r_\phi(x,y)$ | chosen / rejected | 1（隐式） |
| DPO | log-ratio $\beta \log \frac{\pi_\theta}{\pi_{\text{ref}}}$ | chosen / rejected | $\beta$（显式控制 margin） |
| InfoNCE | 嵌入空间余弦相似度 | 正对 / batch 内负对 | $\tau \in [0.05, 0.1]$ |

三者在数学上都可还原为**成对样本在特定度量空间中的排序损失**。DPO 的创新在于将对比空间从"外部 RM 的标量"转为"policy 自身的 log-ratio"——消除了独立 RM。

#### 11.5.4.4 SimCSE：句子嵌入的对比学习

SimCSE（Gao et al., EMNLP 2021）是句子嵌入领域的里程碑工作，以极简的对比学习框架刷新了 STS（Semantic Textual Similarity）基准。

**核心方法**：

**无监督 SimCSE**：同一句子经过 BERT 两次前向传播（使用不同的 Dropout mask），得到两个嵌入 $h_i$ 和 $h_i^+$。$h_i$ 和 $h_i^+$ 互为正对；batch 中其他句子的嵌入为负对。损失为：

$$
\mathcal{L}_{\text{unsup}} = -\sum_{i=1}^{B} \log \frac{\exp(\text{sim}(h_i, h_i^+) / \tau)}{\sum_{j=1}^{B} \exp(\text{sim}(h_i, h_j^+) / \tau)}
$$

- **Dropout 作为最小数据增广**：关掉 dropout 会导致表示坍缩（所有句子映射到同一向量）——证明 dropout noise 提供了足够的"语义扰动"来维持对比信号
- **无监督 SimCSE 即达到 76.3% STS-B Spearman 相关系数**，超过之前的监督方法

**有监督 SimCSE**：利用 NLI（Natural Language Inference）数据集，将 entailed pairs 作为正对、contradiction pairs 作为负对（hard negatives）：

$$
\mathcal{L}_{\text{sup}} = -\sum_{i=1}^{B} \log \frac{\exp(\text{sim}(h_i, h_i^+) / \tau)}{\exp(\text{sim}(h_i, h_i^+) / \tau) + \sum_{j=1}^{B} \exp(\text{sim}(h_i, h_j^-) / \tau)}
$$

- 同时使用 in-batch negatives + annotated hard negatives
- 监督 SimCSE 达到 81.6% STS-B Spearman 相关系数

**理论分析——Alignment and Uniformity**：

SimCSE 从理论上证明，对比学习目标将预训练嵌入的各向异性（anisotropic）空间正则化为更均匀（uniform）的空间。BERT 的原始嵌入集中在狭窄的锥形区域（各向异性）——这解释了为什么直接使用 BERT 的 [CLS] 输出的 STS 效果差。SimCSE 的对比训练**将嵌入拉向均匀分布**（uniformity），同时将对齐的正对（alignment），从而显著提升语义相似度质量。

**PyTorch 实现**（精简版，~20 行）：

```python
import torch
import torch.nn.functional as F

def simcse_loss(z1, z2, temperature=0.05):
    """
    z1, z2: (B, D) — 同一批句子经两次 dropout 的嵌入
    """
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    
    # 拼接：每个句子以 z1 为 query，(z1, z2) 交叉作为正对
    z = torch.cat([z1, z2], dim=0)       # (2B, D)
    sim = z @ z.T / temperature           # (2B, 2B)
    
    # 正对标签
    B = z1.shape[0]
    labels = torch.arange(B, device=z.device)
    labels = torch.cat([labels + B, labels])
    
    # mask 掉自身
    sim = sim.masked_fill(torch.eye(2*B, device=z.device, dtype=torch.bool), float('-inf'))
    
    return F.cross_entropy(sim, labels)

# 使用
h1 = bert(sentences, dropout=True)   # dropout mask 1
h2 = bert(sentences, dropout=True)   # dropout mask 2
loss = simcse_loss(h1, h2)
```

#### 11.5.4.5 对比学习 vs 交叉熵：表示学习视角

对比学习（InfoNCE）和交叉熵（Cross-Entropy）在数学上密切相关，但在表示学习中有本质差异。

**数学等价性**：当类别数等于 batch size 且每个样本是一个独立类别时，InfoNCE 退化为交叉熵：

$$
\mathcal{L}_{\text{CE}} = -\sum_{i=1}^{B} \log \frac{\exp(w_{y_i}^T h_i)}{\sum_{j=1}^{V} \exp(w_j^T h_i)}
$$

InfoNCE 将 $V$ 个固定分类器权重 $w_j$ 替换为 batch 内样本的嵌入 $h_j$——相当于**每个 batch 动态构造"分类器"**。

**核心差异**：

| 维度 | 交叉熵（分类） | 对比学习（InfoNCE） |
|:----|:------------|:------------------|
| 分类器 | 固定权重矩阵 $W \in \mathbb{R}^{V \times D}$ | 动态嵌入 $h_j$（batch 内样本） |
| 类别数 | 固定（如 32K vocab） | 动态（batch size $B$） |
| 优化目标 | 最大化正确类的 logit | 最大化正样本对的互信息下界 |
| 表示空间 | 无显式几何约束 | 强制超球面均匀分布 |
| 泛化 | 依赖固定的类别体系 | 样本级判别——更具迁移性 |
| 计算 | $O(BV)$（当 $V$ 很大时昂贵） | $O(B^2)$（batch 内 pairwise） |
| 梯度 | $B \times V$ 的路由 | $B \times B$ 的路由 |

**为什么对比学习更适合表示学习**？

1. **类别无关（class-agnostic）**：对比学习不依赖预定义的类别体系，学到的表示可以直接迁移到不同下游任务——这是预训练-微调范式的核心需求
2. **实例判别（instance discrimination）**：每个样本自身是一个"类别"，迫使编码器捕捉细粒度语义差异——减少了"记忆类别标签"的 shortcut
3. **各向同性（isotropy）**：对比损失天然推动嵌入在超球面上均匀分布（Wang & Isola, 2020），而交叉熵训练的表示往往各向异性——集中在空间的狭窄区域
4. **温度敏感度**：交叉熵有温度参数（softmax temperature），但通常设为 1；对比学习中温度是关键超参，精细控制着"难负样本"的权重

**何时用哪种？**

- **分类 / 语言建模任务**：交叉熵是自然选择——固定词表，需要精确概率估计
- **表示学习 / 检索 / 对齐任务**：对比学习显著优于交叉熵——CLIP（图文对齐）、SimCSE（句子嵌入）、E5/BGE（通用文本嵌入）均基于对比学习
- **RLHF 对齐**：DPO/RM 训练实为特殊形式的对比学习——在 preference 空间中区分 chosen vs rejected

**冷知识——MoCo 与 queue**：早期的对比学习方法如 MoCo（He et al., CVPR 2020）使用动量队列（momentum queue）存储大量负样本（65,536），以解决 batch size 受限的问题。现代 LLM 训练中通常 batch size 已足够大（如 CLIP 用 32K batch），不再需要 queue 机制——**大 batch 是使 InfoNCE 有效的工程前提**，因为 batch size 直接决定了负样本数量，进而影响互信息下界的紧度。

---

## 参考来源

- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — Su et al., 2021. [§11.2.1]
- [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135) — Dao et al., NeurIPS 2022. [§11.1.3]
- [vLLM: PagedAttention](https://arxiv.org/abs/2309.06180) — Kwon et al., SOSP 2023. [§11.1.4]
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) — Zhang & Sennrich, NeurIPS 2019. [§11.3.1]
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) — Touvron et al., 2023. [§11.3.3 SwiGLU]
- [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311) — Chowdhery et al., JMLR 2022. [§11.3.3 SwiGLU]
- [YaRN: Efficient Context Window Extension of LLMs](https://arxiv.org/abs/2309.00071) — Peng et al., 2023. [§11.2.2]
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — DeepSeek-AI, 2024. [§11.2.2]
- [Neural Machine Translation of Rare Words with Subword Units (BPE)](https://arxiv.org/abs/1508.07909) — Sennrich et al., ACL 2016. [§11.4.1]
- [SentencePiece: A simple and language independent subword tokenizer](https://arxiv.org/abs/1808.06226) — Kudo & Richardson, 2018. [§11.4.2]
- [Subword Regularization: Improving Neural Network Translation Models](https://arxiv.org/abs/1804.10959) — Kudo, ACL 2018. [§11.4.2]
- [DeepSeek-V4 Technical Report](https://arxiv.org/abs/2606.19348) — DeepSeek-AI, 2025. [§11.5.3]
- [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) — van den Oord et al., 2018. **InfoNCE 损失的原始提出**，证明 InfoNCE 是互信息的下界。 [§11.5.4.1]
- [Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020) — Radford et al., ICML 2021. **对称 InfoNCE + 大规模图文对比预训练**。 [§11.5.4.1]
- [Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere](https://arxiv.org/abs/2005.10242) — Wang & Isola, ICML 2020. **对比损失的 Alignment/Uniformity 分解**，解释了温度 $\tau$ 的作用。 [§11.5.4.1, §11.5.4.4, §11.5.4.5]
- [A Simple Framework for Contrastive Learning of Visual Representations (SimCLR)](https://arxiv.org/abs/2002.05709) — Chen et al., ICML 2020. **NT-Xent 损失 + 大 batch 对比学习**，系统研究了增广、投影头、batch size 的效应。 [§11.5.4.1]
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) — Rafailov et al., NeurIPS 2023. **DPO 损失的推导**，BT 模型下的闭式解将 RLHF 转化为对比形式的分类损失。 [§11.5.4.3]
- [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155) — Ouyang et al., NeurIPS 2022. **RLHF 标准流程**，包含 RM 的 Bradley-Terry 偏好训练。 [§11.5.4.2]
- [SimCSE: Simple Contrastive Learning of Sentence Embeddings](https://arxiv.org/abs/2104.08821) — Gao et al., EMNLP 2021. **无监督/有监督 SimCSE**，dropout 作为最小数据增广的对比句子嵌入。 [§11.5.4.4]
- [Momentum Contrast for Unsupervised Visual Representation Learning (MoCo)](https://arxiv.org/abs/1911.05722) — He et al., CVPR 2020. **动量队列**存储大量负样本，解决小 batch size 对比学习问题。 [§11.5.4.5]
- [Bootstrap Your Own Latent (BYOL)](https://arxiv.org/abs/2006.07733) — Grill et al., NeurIPS 2020. **不使用负样本的自监督学习**，target network + momentum encoder 范式。 [§11.5.4.5]
