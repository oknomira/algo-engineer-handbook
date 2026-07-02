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

训练时：

$$h = W_0 x + \frac{\alpha}{r} BA x$$

其中 $\alpha$ 是缩放超参数，控制 LoRA 更新的影响强度。推理时可以将 $BA$ 合并回 $W_0$，**不引入任何推理延迟**：

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA$$

### 5.3.3 参数规模

对于 $d=4096, k=4096, r=8$ 的标准 Transformer 层：
- 原始权重：$4096 \times 4096 \approx 16.8M$ 参数
- LoRA 权重：$4096 \times 8 + 8 \times 4096 \approx 65K$ 参数
- **节省比例**：$\sim 0.4\%$ 的原始参数量

### 5.3.4 典型选择

| 超参数 | 推荐值 | 说明 |
|--------|--------|------|
| **$r$** | 8-64 | 越小的秩，参数量越少，但表达能力有限。7B 模型选 16-32，70B 模型可选 64+ |
| **$\alpha$** | 16-32 | 缩放因子。$\alpha / r$ 通常在 1-4 之间 |
| **目标模块** | Q, V | 通常在 Attention 的 Q 和 V 投影上加 LoRA。经验：Q+V 效果最好 |
| **dropout** | 0.05-0.1 | LoRA 层的 dropout，防止过拟合 |

（参考：Hu et al., 2021, "LoRA: Low-Rank Adaptation of Large Language Models" [2106.09685]）

---

## 5.4 LoRA 的演进

### 5.4.1 QLoRA（Quantized LoRA）

QLoRA（Dettmers et al., 2023）将 LoRA 与量化结合，让**单卡 24GB 显存微调 65B 模型**成为可能。

核心创新：
- **NF4 数据类型**（Normal Float 4-bit）：专门为神经网络权重分布设计的 4-bit 量化格式
- **双重量化**：对量化常数（scale factor）再做一层量化
- **分页优化器**：利用 CPU 内存暂存优化器状态

$$W_{\text{base}} = \text{dequantize}(W_{\text{NF4}})$$
$$W' = W_{\text{base}} + BA$$

基座模型以 4-bit 量化存储，LoRA 部分以完整精度训练。

**显存对比**（7B 模型微调）：

| 方法 | 显存占用 | 效果 |
|------|---------|------|
| 全参微调 | ~56 GB | 参考基线 |
| LoRA (r=16) | ~20 GB | 接近全参 |
| **QLoRA** (r=16, 4-bit) | **~6 GB** | 接近全参 |

（参考：Dettmers et al., 2023, "QLoRA: Efficient Finetuning of Quantized Language Models" [2305.14314]）

### 5.4.2 DoRA（Weight-Decomposed Low-Rank Adaptation）

DoRA（Liu et al., 2024）将权重分解为**幅度（magnitude）**和**方向（direction）**，只对方向部分应用低秩更新：

$$W' = m \frac{W_0 + BA}{\|W_0 + BA\|}$$

- $m$：可学习的幅度向量（$\mathbb{R}^{k}$）
- $BA$：对方向的低秩修正
- $\|\cdot\|$：列向量的范数归一化

**效果**：在多项基准上优于标准 LoRA，尤其在低秩（$r=8$）场景下。

### 5.4.3 MoRA（Mixture-of-Experts Low-Rank Adaptation）

MoRA 是专门为 **MoE 模型** 设计的 PEFT 方法。核心思想：
- 对 MoE 模型来说，**不同专家可能需要不同的适配参数**
- MoRA 为每个专家学习独立的低秩适配器
- 在保持参数量可控的同时，允许每个专家"特化适配"

### 5.4.4 ReFT（Representation Fine-Tuning）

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

生产环境中，可以在同一基座模型上同时加载多个 LoRA 适配器，请求过来时按需切换：

```
基座模型（共享）
  ├── LoRA-A：代码助手（专门针对代码优化）
  ├── LoRA-B：翻译适配器（针对多语言优化）
  ├── LoRA-C：客服适配器（针对客服场景优化）
  └── LoRA-D：医学适配器（针对医学领域优化）
```

vLLM 和 SGLang 等推理引擎原生支持 Multi-LoRA 调度。

### 5.7.2 LoRA Merge 与卸载

训练完成后，可以将 LoRA 权重合并到基座模型中：

```python
model = PeftModel.from_pretrained(base_model, lora_path)
merged_model = model.merge_and_unload()
```

- **merge 后**：推理无额外开销，但 LoRA 权重不可逆地写入模型
- **不 merge**：保持 LoRA 独立，可随时切换

### 5.7.3 多 LoRA 组合

可以将不同 LoRA 适配器的权重进行线性组合：

$$W_{\text{combined}} = W_0 + \lambda_1 B_1 A_1 + \lambda_2 B_2 A_2 + ...$$

这种现象被称为 **LoRA Soup**，在任务冲突较小的情况下可以有效组合多个适配器的能力。

---

## 参考来源

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — Hu et al., ICLR 2022. [Used for: §5.3]
- [QLoRA: Efficient Finetuning of Quantized Language Models](https://arxiv.org/abs/2305.14314) — Dettmers et al., NeurIPS 2023. [Used for: §5.4.1]
- [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) — Liu et al., ICML 2024. [Used for: §5.4.2]
- [Adapter: Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751) — Houlsby et al., ICML 2019. [Used for: §5.2]
- [P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning Universally Across Scales and Tasks](https://arxiv.org/abs/2110.07602) — Liu et al., ACL 2022. [Used for: §5.5.2]
- [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190) — Li & Liang, ACL 2021. [Used for: §5.5.3]
- [LLaMA-Factory GitHub](https://github.com/hiyouga/LLaMA-Factory) — hiyouga et al. [Used for: §5.7]
- [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206) — Zhou et al., NeurIPS 2023. [Used for: §5.1 (motivation)]
