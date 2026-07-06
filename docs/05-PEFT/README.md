# 05 参数高效微调（PEFT）

> 在有限算力下高效微调大模型：LoRA 及其演进、适配器方法、实践选型。

---

## 5.1 为什么需要 PEFT

全参数微调（Full Fine-Tuning）在大模型场景下面临三个核心问题：

1. **显存不可及**：全参微调需要同时存储优化器状态（Adam 约 16 bytes/参数）、梯度和参数。7B 模型全参微调需要 ~56GB VRAM（单卡 A100-80G 勉强可行），70B 模型需要 ~560GB（多卡必须）
2. **灾难性遗忘**：全参微调显著改变模型权重，容易破坏预训练习得的通用知识
3. **多任务服务**：每个任务一个完整模型副本，存储成本线性增长

**PEFT（Parameter-Efficient Fine-Tuning）** 通过只更新少量额外参数或只更新参数的子集来解决上述问题，同时尽量保持全参微调的效果。

---

## 5.2 适配器方法（Adapter）

Adapter（Houlsby et al., 2019）是最早的 PEFT 方法之一。

### 5.2.1 基本原理

在 Transformer 的每个子层（Attention 和 FFN 之后）插入 bottleneck 结构：

```
Adapter(x) = W_up · ReLU(W_down · x) + x
```

- $W_{\text{down}} \in \mathbb{R}^{d \times r}$：下投影（降维）
- $W_{\text{up}} \in \mathbb{R}^{r \times d}$：上投影（升维）
- $r \ll d$：bottleneck 维度

Adapter 方法添加约 **2-5%** 的额外参数（取决于 $r$ 的选择）。

### 5.2.2 局限

- 推理阶段需要额外的前向计算（序列中每个 token 都要过 Adapter）
- 多 Adapter 组合需要注意力机制（AdapterFusion）
- 已被更高效的 LoRA 方法全面取代

---

## 5.3 LoRA（Low-Rank Adaptation）⭐

LoRA（Hu et al., 2021）是当前最广泛使用的 PEFT 方法，也是后续众多改进的基础。

### 5.3.1 核心洞察

LoRA 基于一个关键观察：**预训练模型具有很低的"内在维度"**（intrinsic dimension）。微调过程中权重的变化 $\Delta W$ 可以被一个低秩矩阵分解近似：

$$W' = W_0 + \Delta W = W_0 + BA$$

其中：
- $W_0 \in \mathbb{R}^{d \times k}$：冻结的预训练权重
- $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$：可训练的低秩矩阵
- $r \ll \min(d, k)$：秩（rank），通常取 8-256

### 5.3.2 LoRA 的计算

训练时，前向计算为：

$$h = W_0 x + \frac{\alpha}{r} BA x$$

其中 $\alpha$ 是缩放超参数，控制 LoRA 更新的影响强度。$\alpha$ 和 $r$ 共同决定 LoRA 学习的"步长"——$\alpha/r$ 是实际生效的缩放：

$$h = W_0 x + \underbrace{\frac{\alpha}{r} \cdot BA x}_{\text{对学习率的等效放大}}$$

推理时可以将 $BA$ 合并回 $W_0$，**不引入任何推理延迟**：

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA$$

### 5.3.3 梯度分析：LoRA 如何学习？

理解 LoRA 的梯度流有助于调参和调试。对损失 $L$ 关于 $A$ 和 $B$ 的梯度：

$$\frac{\partial L}{\partial A} = \frac{\alpha}{r} \cdot B^T \\frac{\partial L}{\partial h} x^T$$

$$\frac{\partial L}{\partial B} = \frac{\alpha}{r} \cdot \\frac{\partial L}{\partial h} (Ax)^T$$

两个关键观察：

1. **A 的梯度依赖 B**：训练初期 $B=0$（标准初始化），此时 A 的梯度也为零。这是有意设计——$\Delta W = BA$ 初始为零，保证微调从预训练权重的准确复制开始
2. **B 的梯度依赖 Ax**：当 $r$ 较小时，$A \\in \\mathbb{R}^{r \\times k}$ 的秩受限，Ax 的维度也受限——这相当于对输入 $x$ 做了一次**信息压缩**，再用于更新 B

> **工程直觉**：LoRA 的 $B^T \\cdot dL/dh$ 项意味着上游任务的梯度通过 $B$ 反传到 $A$。如果 $B$ 的初始化为零，则第一轮前向传播中 $A$ 不产生任何效果（因为 $BAx = 0$），梯度全部通过 $W_0$ 流动。随着 $B$ 被更新为非零，$A$ 也开始接收有用的梯度信号。这个两阶段启动过程是 LoRA 训练早期 loss 下降慢于全参微调的原因之一。

### 5.3.4 初始化与缩放：$\alpha$ 和 $r$ 的设计哲学

LoRA 论文建议 $A$ 用 Kaiming/随机高斯初始化，$B$ 初始化为零矩阵。这意味着：

$$\Delta W_{\\text{init}} = B_0 A_0 = 0 \\cdot A_0 = 0$$

$\alpha/r$ 的设计目标：当调整秩 $r$ 时，保持更新幅度大致不变。例如从 $r=8$ 调到 $r=16$ 时，如果不调整 $\alpha$，$\alpha/r$ 会从 $16/8=2$ 降到 $16/16=1$，更新幅度减半。正确的做法是同步调整 $\alpha$ 使 $\alpha/r$ 保持稳定。

**$\alpha/r$ 典型取值**：

| $\alpha/r$ 比 | 效果 | 适用 |
|:------------:|------|------|
| 1.0 | 保守更新 | 大学习率、数据量充足 |
| 2.0 | **推荐默认** | 大多数微调任务 |
| 4.0 | 激进更新 | 小数据集、需要大幅改变行为 |

> 实践中很多用户把 $\alpha$ 设为 $r$ 的 2 倍（$\alpha = 2r$），然后固定学习率。这样更改 $r$ 时自动保持了 $\alpha/r = 2$。

### 5.3.5 秩（Rank）的选择：实验指南

LoRA 论文（Hu et al., 2021）的核心实验发现：

| $r$ | 可训练参数（7B, Q+V） | 相对效果 | 推荐场景 |
|:---:|---------------------|:--------:|---------|
| 1 | ~4K | ~85-90% | 极轻量适配（移动端） |
| 4 | ~16K | ~90-93% | 简单任务（情感分类） |
| 8 | ~32K | **~95-97%** | ⭐ **通用推荐** |
| 16 | ~65K | ~96-98% | 复杂指令跟随、多任务 |
| 64 | ~260K | ~97-99% | 领域特化、高要求生成 |
| 256 | ~1M | ~98-99% | 接近全参微调效果 |

**选择直觉**：
- **任务越"远"（预训练分布外），需要的秩越高。** 例如代码补全 $r=8$ 可能足够，但医学诊断 $r=64+$ 效果更好
- **模型越大，有效秩可以越低。** Aghajanyan et al. (2020) 发现大模型的 intrinsic dimension 更低——70B 模型的 8 秩 LoRA 可能已经捕获了足够的变化空间
- **秩不是越大越好**——$r=512$ 时 LoRA 几乎退化为全参微调的低秩近似，训练不稳定且不如直接做全参微调

**实验方法**：逐步增加 $r$（4 → 8 → 16 → 32），观察验证集指标。当 $r$ 翻倍但提升 <1% 时，说明已触及当前任务的有效秩上限。

（参考：Hu et al., 2021, "LoRA: Low-Rank Adaptation of Large Language Models" [2106.09685]）

---

## 5.4 LoRA 的演进

### 5.4.1 QLoRA（Quantized LoRA）

QLoRA（Dettmers et al., 2023）将 LoRA 与量化结合，让**单卡 24GB 显存微调 65B 模型**成为可能。

核心创新：

- **NF4 数据类型**（Normal Float 4-bit）：专门为神经网络权重分布设计的 4-bit 量化格式。不同于标准 INT4 的均匀量化，NF4 假设权重服从零均值正态分布，在概率密度高的区域分配更多量化 bin。每个 4-bit bin 的边界由正态分布的等概率分位数确定
- **双重量化**：不仅对权重做 NF4 量化，还对量化过程中产生的 **scale factor（缩放常数）** 再做一次 8-bit Float Quantile 量化。Scale factor 本身也占用显存（每 64 个权重有一个 scale），二次量化将其从 32-bit 压到 8-bit——节省约 0.5 bits/参数的额外开销
- **分页优化器**：利用 CPU 内存暂存优化器状态。当 GPU 显存不足时，将优化器状态分页到 CPU，需要时再换入。这对 65B 模型的 Adam 优化器状态（~780GB）尤为关键

$$W_{\text{base}} = \text{dequantize}(W_{\text{NF4}})$$
$$W' = W_{\text{base}} + BA$$

基座模型以 NF4 量化存储（约 4-bit/参数），LoRA 部分以 BF16 精度训练。前向传播时，对当前层的 NF4 权重实时解量化 → 加上 LoRA 更新 → 计算输出。反向传播时，梯度只流过 LoRA 参数，不解量化回基座权重（梯度不会流过量化-解量化操作）。

**显存分解**（7B 模型微调）：

| 组件 | 全参微调 | LoRA (r=16) | QLoRA (r=16, 4-bit) |
|------|---------|------------|---------------------|
| 模型权重 | 14 GB (BF16) | 14 GB (BF16) | 3.5 GB (NF4) |
| 优化器状态 | 56 GB (Adam) | 0.25 GB | 0.25 GB (分页到 CPU) |
| 梯度 | 14 GB | 0.25 GB | 0.25 GB |
| **总计** | **~84 GB** | **~15 GB** | **~4 GB GPU + CPU 卸载** |

> QLoRA 的本质是**用精度换显存**。NF4 的精度损失（相对 BF16）在小数据集微调时影响微乎其微，因为微调信号本身较弱，量化噪声被 LoRA 的低秩约束进一步平滑。

（参考：Dettmers et al., 2023, "QLoRA: Efficient Finetuning of Quantized Language Models" [2305.14314]）

### 5.4.2 DoRA（Weight-Decomposed Low-Rank Adaptation）

DoRA（Liu et al., 2024）将权重分解为**幅度（magnitude）**和**方向（direction）**，只对方向部分应用低秩更新：

$$W' = m \frac{W_0 + BA}{\|W_0 + BA\|}$$

- $m$：可学习的幅度向量（$\mathbb{R}^{k}$），初始化为 $\|W_0\|$ 的列范数
- $BA$：对方向的低秩修正
- $\|\cdot\|$：列向量的范数归一化

**动机**：全参微调的分析发现，微调主要改变的是**方向**而非幅度。将方向（高维向量空间中的角度）和幅度（缩放）解耦后，LoRA 可以更高效地分配其低秩容量——将能力集中在方向调整上。在多项基准上优于标准 LoRA，尤其在低秩（$r=8$）场景下。

### 5.4.3 MoRA：MoE 模型的 PEFT 🔥

MoRA（Mixture-of-Experts Low-Rank Adaptation）针对 MoE 模型的结构特点设计适配策略。在标准 Dense Transformer 中，所有 token 共享同一组 FFN 权重——LoRA 加在所有 token 的同一组权重上，更新是全局的。但在 MoE 模型中，**不同专家处理不同 token**，每个专家形成了独立的子网络。

**MoE 中 LoRA 的特殊挑战**：

1. **专家路由不均衡**：热门专家处理的 token 多，LoRA 梯度信号足；冷门专家处理的 token 少，LoRA 几乎学不到东西
2. **共享 vs 路由专家的适配差异化**：共享专家（Shared Expert，所有 token 必经）需要捕捉通用模式，路由专家需要领域特化——两种专家的低秩更新应有所不同
3. **Router 的灾难性改变**：如果对 Router 本身加 LoRA，可能导致专家分配模式剧烈变化，训练路径破坏预训练的负载均衡

**MoRA 的三级策略**：

| 层级 | 策略 | 操作 | 适用 |
|------|------|------|------|
| **L1: 专家级 LoRA** | 每个路由专家配备独立的 LoRA 适配器 | 专家数 $N \times$ 一个 LoRA 的参数量 | 专家数少（<8） |
| **L2: 共享专家 LoRA** | 共享专家用标准 LoRA，路由专家**不微调** | 只训练 very small 的共享适配 | 领域适配，保持通用性 |
| **L3: Router-aware LoRA** | 根据 Router 输出加权 LoRA 更新 | $y = W_0 x + \sum_i G_i(x) \cdot B_i A_i x$ | 精细 MoE 控制 |

实践中 L2 最为常见——对共享专家加 LoRA 可以注入新领域知识，同时保留路由专家原有的专业化分工。对路由专家加 LoRA 容易破坏专家已学会的特殊化模式。

> 在 MoE 模型上做 PEFT 的核心原则：**优先适配共享专家和 Attention，不要动 Router。** 路由结构一旦被扰动，恢复成本远高于收益。

### 5.4.4 PiSSA：用主奇异值初始化 LoRA 🔥

标准 LoRA 用随机高斯初始化 $A$、零初始化 $B$，即 $\Delta W$ 从零开始学习。PiSSA（Principal Singular values and Singular vectors Adaptation, Meng et al., 2024）提出一个反直觉的做法：**用预训练权重本身的 SVD 分解来初始化 LoRA**。

**核心思想**：

$$W_0 = U\Sigma V^T$$

保留前 $r$ 个最大的奇异值和对应的奇异向量作为 LoRA 的初始化：

$$A = V_{:,:r}^T, \quad B = U_{:,:r} \Sigma_{:r,:r}$$

然后将这部分从 $W_0$ 中减去：

$$W_{\text{residual}} = W_0 - BA$$

**动机**：前 $r$ 个主奇异向量捕捉了 $W_0$ 中最重要的变换方向。用它们初始化 LoRA 意味着微调从"最重要的方向"开始搜索，而不是从零开始。这等价于在微调开始时将预训练权重的主成分"剥离"给 LoRA 管理，让 LoRA 从一开始就有方向感。

**效果**：在数学推理和代码生成等需要大幅改变模型行为的任务上，PiSSA 收敛速度快于标准 LoRA。但与 LoRA 一样，合并后无推理开销。

> PiSSA 和标准 LoRA 的对比可以理解为：**LoRA 是从预训练权重的"旁边"开辟新路径；PiSSA 是从预训练权重中"切出"最重要的几条路径交给 LoRA 专门优化。**

### 5.4.5 rsLoRA：高秩下的稳定缩放

标准 LoRA 在低秩（$r \le 16$）时表现稳定，但当 $r$ 增大到 64-256 时会出现训练不稳定。rsLoRA（rank-stabilized LoRA, Kalajdzievski, 2023）指出问题出在**缩放因子与秩的耦合**。

**问题**：标准 LoRA 的更新为 $\frac{\alpha}{r} BA x$。当 $r$ 增大时，$BA$ 中有更多参数，$\frac{\alpha}{r}$ 会变小。两者的乘积效应难以预测——有时更新幅度随 $r$ 增加反而衰减。

**rsLoRA 的修正**：将缩放因子改为 $\frac{\alpha}{\sqrt{r}}$：

$$h = W_0 x + \frac{\alpha}{\sqrt{r}} BA x$$

这使得 LoRA 更新的 Frobenius 范数期望值在不同 $r$ 下保持稳定。当用户希望用大秩（$r=128-512$）接近全参微调效果时，rsLoRA 比标准 LoRA 更稳定。

### 5.4.6 ReFT（Representation Fine-Tuning）

ReFT（Wu et al., 2024）从表示层面进行微调，而非权重层面。在隐藏表示上学习线性变换，而非更新权重矩阵。

**定位**：属于较新的实验性方法，目前在效果上尚未系统性地超越 LoRA。

---

## 5.5 Prompt Tuning / Prefix Tuning

### 5.5.1 Soft Prompt / Prompt Tuning

在输入序列前添加可学习的连续向量（soft prompt）：

$$x' = [\theta_1, \theta_2, ..., \theta_p, x_1, x_2, ..., x_n]$$

- $\theta_i$：可学习的 prompt token（通常 10-100 个）
- $x_i$：原始输入 token 的 embedding

**优点**：参数量极小（$p \times d$），只更新 0.001-0.01% 参数
**缺点**：效果通常不如 LoRA，尤其在需要深层适配的任务上

### 5.5.2 P-Tuning v1/v2

P-Tuning v2（Liu et al., 2022）将 soft prompt 从输入层扩展到**每一层的 hidden state**：

- **v1**：只在输入层加 soft prompt
- **v2**：在每一层 Transformer 前加 soft prompt（类似于 Prefix Tuning）

P-Tuning v2 在小模型上效果更好，但在大模型上被 LoRA 全面超越。

### 5.5.3 Prefix Tuning

在每一层的 Attention key/value 前插入可学习的前缀向量 $P_k, P_v$：

$$\text{head}_i = \text{Attention}(QW_i^Q, [P_k, KW_i^K], [P_v, VW_i^V])$$

Prefix Tuning 的参数量随层数和前缀长度线性增长。在长前缀设置下效果接近 LoRA，但推理时需要重算前缀，延迟更差。

---

## 5.6 PEFT 方法对比与选型

| 方法 | 额外参数 | 显存节省 | 效果（相对全参） | 推理延迟 | 适用场景 |
|------|---------|---------|:--------------:|:--------:|---------|
| **全参微调** | 100% | 1× | 100% | 无增加 | 有充足算力 |
| **LoRA** (r=16) | ~0.1-0.5% | 3-5× | ~95-99% | 无（可合并） | ⭐ **通用推荐** |
| **QLoRA** (4-bit) | ~0.1-0.5% | 8-10× | ~93-98% | 无（基座需解量化） | 资源受限首选 |
| **DoRA** | ~0.1-0.5% | 3-5× | ~96-99% | 无（可合并） | 低秩场景补充 |
| **PiSSA** | ~0.1-0.5% | 3-5× | ~96-99% | 无（可合并） | SVD 初始化，收敛更快 |
| **rsLoRA** | ~0.1-0.5% | 3-5× | ~97-99% | 无（可合并） | 高秩（$r$ > 64）场景 |
| **Adapter** | ~2-5% | 2-3× | ~90-95% | 有（额外前向） | 已被 LoRA 取代 |
| **Prompt Tuning** | ~0.001% | 几乎不占 | ~80-90% | 无 | 极轻量适配 |
| **Prefix Tuning** | ~0.1-1% | 2-3× | ~90-95% | 有（前缀重算） | 需适配每层 |

### 选型决策流程

```
算力充足？ → 是 → 全参微调
     ↓ 否
需要部署灵活？ → 否 → QLoRA
     ↓ 是
推理延迟敏感？ → 是 → LoRA（可合并）
     ↓ 否
MoE 模型？ → 是 → MoRA
     ↓ 否
标准 Transformer → LoRA（标配）
```

---

## 5.7 PEFT 实践

### 5.7.1 Multi-LoRA 服务

生产环境中，可以在同一基座模型上同时加载多个 LoRA 适配器，请求到来时按需切换。vLLM 和 SGLang 等推理引擎原生支持 Multi-LoRA 调度。

**S-LoRA / Punica 架构**（Sheng et al., 2023）：

Multi-LoRA 服务的核心挑战是**显存-延迟权衡**。加载 $K$ 个 LoRA 适配器意味着额外 $K \times$ LoRA 大小的 GPU 显存。Punica（vLLM 的 Multi-LoRA 后端）通过以下设计解决：

1. **分段 GPU 内存管理**：将 LoRA 权重分为两部分——$A$ 矩阵（输入侧）常驻 GPU 显存，$B$ 矩阵（输出侧）在请求到来时按需换入。因为 $B$ 的访问模式与请求紧密耦合，可以按 batch 粒度调度
2. **CUDA Graph 预编译**：为每个 LoRA 变体预编译独立的 CUDA kernel graph。当请求到达时，直接调用对应 graph，避免 JIT 编译延迟
3. **LoRA 权重缓存**：热门的 LoRA 适配器保持在 GPU 显存中，冷门的换出到 CPU——类似操作系统页面置换策略

```
Single GPU, 500+ LoRA adapters:
  GPU 显存: 基座模型 (14 GB) + LoRA-A 矩阵常驻 (~2 GB for 500 adapters)
  CPU 内存: LoRA-B 矩阵缓存 (~8 GB for 500 adapters)
  延迟: <1ms 额外开销（CUDA Graph 调用 + B 矩阵换入）
```

### 5.7.2 LoRA Merge 与卸载

训练完成后，可以将 LoRA 权重合并到基座模型中：

```python
model = PeftModel.from_pretrained(base_model, lora_path)
merged_model = model.merge_and_unload()
```

- **merge 后**：推理无额外开销，但 LoRA 权重不可逆地写入模型
- **不 merge**：保持 LoRA 独立，可随时切换

**合并策略**（在处理多 LoRA 融合时）：

| 策略 | 做法 | 适用 |
|------|------|------|
| **线性合并** | $W = W_0 + \sum \lambda_i B_i A_i$ | 同类型任务、冲突小 |
| **TIES 合并** | 去冗余 + 符号投票 + 加权合并 | 多任务冲突较大时 |
| **DARE** | 随机丢弃部分 delta 再合并 | 防止过拟合到单个任务 |

TIES（Trim, Elect Sign, and Merge）三步：
1. **Trim**：保留每个 LoRA delta 中幅度最大的 top-p% 参数，其余归零——去除弱信号
2. **Elect Sign**：对每个参数的跨 LoRA 符号进行投票，取多数符号
3. **Merge**：对符号一致的部分做加权平均

DARE（Drop And REscale）更为简单直接——随机丢弃 p% 的 delta 值（设为零），然后将剩余的值放大 $1/(1-p)$ 倍保持期望幅度。这种方法在实践中意外地有效。

### 5.7.3 多 LoRA 组合

可以将不同 LoRA 适配器的权重进行线性组合：

$$W_{\text{combined}} = W_0 + \lambda_1 B_1 A_1 + \lambda_2 B_2 A_2 + ...$$

这种现象被称为 **LoRA Soup**。在实践中发现：

- **任务正交时（如翻译 + 代码）**：直接平均（$\lambda_i = 1/K$）通常效果良好
- **任务冲突时（如助手 + 安全对齐）**：需要网格搜索最优 $\lambda$，或使用 TIES/DARE
- **LoRA 的数量上限**：约 3-5 个适配器之后，组合效果开始衰退

### 5.7.4 LoRA 训练实用技巧

**① LoRA 目标模块的选择**

| 配置 | 效果 | 参数量 | 推荐场景 |
|------|------|--------|---------|
| Q+V only | **推荐默认** | 最少 | 绝大多数任务 |
| Q+K+V+O | +1-2% 效果 | +50% 参数 | 复杂生成任务 |
| Q+K+V+O + FFN gate/up/down | +2-5% 效果 | +150% 参数 | 接近全参微调 |

> 实验共识：Attention 的 Q 和 V 是 LoRA 的"甜点"——K 主要影响位置编码的注意力分布（相对稳定），O 是拼接后的二次投影（对注意力模式的影响间接）。Q 决定了"关注什么"，V 决定了"输出什么"，两者是最直接的干预点。

**② 学习率设置**

- LoRA 的学习率通常比全参微调**高 1 个数量级**：全参用 2e-5，LoRA 可用 2e-4
- 原因：LoRA 的参数是从零初始化的（$B=0$），需要更快地逃离零点
- 配合 warmup：前 10% 步数从 0 线性增长到目标 lr

**③ 防止过拟合**

- LoRA 参数量小但灵活性不低——在极小数据集（<1000 条）上同样会过拟合
- 对策：增加 LoRA dropout（0.1 → 0.2）、减小学习率、早停（validation loss 连续 3 轮不降）
- QLoRA 的量化噪声实际上起到了隐式正则化作用，在小数据集上反而可能优于标准 LoRA

---

## 参考来源

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — Hu et al., ICLR 2022. [Used for: §5.3]
- [QLoRA: Efficient Finetuning of Quantized Language Models](https://arxiv.org/abs/2305.14314) — Dettmers et al., NeurIPS 2023. [Used for: §5.4.1]
- [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) — Liu et al., ICML 2024. [Used for: §5.4.2]
- [PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models](https://arxiv.org/abs/2404.02948) — Meng et al., 2024. [Used for: §5.4.4]
- [rsLoRA: Rank-Stabilized LoRA](https://arxiv.org/abs/2312.03732) — Kalajdzievski, 2023. [Used for: §5.4.5]
- [S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285) — Sheng et al., 2023. [Used for: §5.7.1]
- [TIES-Merging: Resolving Interference When Merging Models](https://arxiv.org/abs/2306.01708) — Yadav et al., NeurIPS 2023. [Used for: §5.7.2]
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) — Brown et al., NeurIPS 2020. [Used for: §5.3.5 intrinsic dimension reference]
- [Adapter: Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751) — Houlsby et al., ICML 2019. [Used for: §5.2]
- [P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning Universally Across Scales and Tasks](https://arxiv.org/abs/2110.07602) — Liu et al., ACL 2022. [Used for: §5.5.2]
- [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190) — Li & Liang, ACL 2021. [Used for: §5.5.3]
- [LLaMA-Factory GitHub](https://github.com/hiyouga/LLaMA-Factory) — hiyouga et al. [Used for: §5.7]
- [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206) — Zhou et al., NeurIPS 2023. [Used for: §5.1 (motivation)]
