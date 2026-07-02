# 数学基础

> 本文聚焦 **LLM 全流程中实际使用的数学工具**，而非教科书式推导。每个子节只给出：关键公式、几何/工程直觉、在 LLM 中哪里用。

---

## 1.1 线性代数

线性代数是 LLM 中使用频率最高的数学分支——从 Attention 计算到参数更新，从位置编码到模型压缩，每一步都在和矩阵打交道。

### 1.1.1 向量与矩阵基础

**向量范数**：

$$
\|x\|_p = \left(\sum_{i} |x_i|^p\right)^{1/p}
$$

- **L2 范数**（$p=2$）：最常用，梯度裁剪（Gradient Clipping）用它限制梯度总大小
- **L1 范数**（$p=1$）：稀疏正则化，启发某些稀疏 MoE 路由设计

**矩阵范数**：

- **Frobenius 范数**：$\|W\|_F = \sqrt{\sum_{i,j} W_{ij}^2}$，等价于将矩阵拉直后的 L2 范数
- **谱范数**：最大奇异值，用于理解 Lipschitz 常数、GAN 训练中的谱归一化

**线性空间与基变换**：将输入向量在不同基下重新表示——RoPE 旋转位置编码本质就是通过旋转矩阵对 Query/Key 向量做 2D 子空间上的基变换。

### 1.1.2 矩阵分解

**奇异值分解（SVD）**：

$$
A_{m \times n} = U_{m \times m} \Sigma_{m \times n} V_{n \times n}^T
$$

- 奇异值 $\sigma_1 \ge \sigma_2 \ge \cdots$ 反映矩阵在不同方向上的"能量"分布
- 低秩近似：只保留前 $k$ 个最大奇异值，$\tilde{A} = U_{:, :k} \Sigma_{:k, :k} V_{:, :k}^T$ 是 Frobenius 范数下的最优 $k$ 秩近似（Eckart-Young 定理）

**为什么重要**：
- **LoRA**（Low-Rank Adaptation）的核心假设：微调产生的权重变化 $\Delta W$ 是低秩的，可以用 $B_{d \times r} A_{r \times d}$ 近似
- **MLA**（Multi-Head Latent Attention）直接用低秩 Key-Value 压缩，将 $2 \times d \times h$ 的 K/V 缓存压缩到 $d_c \ll d$ 的 latent 空间
- **模型量化**：SVD 可用于分析权重矩阵的有效秩，指导量化精度分配

### 1.1.3 矩阵微积分

LLM 训练中需要计算**标量损失对矩阵参数的梯度**：

- **链式法则**是最核心的工具：$\frac{\partial L}{\partial W} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial W}$
- **Jacobian 矩阵**：向量值函数的梯度，形状为 $\mathbb{R}^{m \times n}$ 输出对 $\mathbb{R}^{n}$ 输入的偏导
- **常见的矩阵求导形式**：

$$
\frac{\partial}{\partial W} \|XW - Y\|_F^2 = 2 X^T (XW - Y)
$$

$$
\frac{\partial}{\partial x} \|x\|_2^2 = 2x
$$

**工程直观**：现代框架的自动微分（Autograd）将模型构建为计算图，每个节点存储 forward 输出和 backward 梯度函数。理解矩阵微积分帮助 debug 梯度异常——例如 Loss Spike 时检查梯度范数是否爆炸/消失。

### 1.1.4 注意力中的线性代数

Attention 计算 $QK^T$ 本质上是**向量相似性度量**：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

- $QK^T$ 的 $(i, j)$ 元素是 Query $i$ 与 Key $j$ 的点积，衡量两向量的余弦相似度（缩放前）
- 缩放因子 $\sqrt{d_k}$：当 $d_k$ 较大时，点积方差随维度线性增长（$\text{Var}(Q_i \cdot K_j) = d_k$），不缩放会导致 softmax 进入极值梯度区
- **softmax 的温度缩放**：将 $\sqrt{d_k}$ 替换为温度参数 $T$ 可以控制注意力分布的尖锐程度——低温使分布更集中（稀疏 Attention），高温使分布更平滑

---

## 1.2 概率论与统计

### 1.2.1 基础分布与采样

| 分布 | 概率形式 | LLM 中的应用 |
|------|---------|-------------|
| **Categorical** | $P(X = i) = p_i$ | 下一个 token 的采样分布（`torch.multinomial`） |
| **Normal** | $\mathcal{N}(\mu, \sigma^2)$ | 初始化、隐变量采样（重参数化技巧） |
| **Uniform** | $U(0, 1)$ | Dropout mask 生成 |

**重参数化技巧（Reparameterization Trick）**：将"从 $p_\theta$ 采样"转化为"从固定噪声分布采样 + 确定性变换"，使采样过程可微：

$$
z \sim \mathcal{N}(\mu_\theta, \sigma_\theta^2) \quad \Rightarrow \quad z = \mu_\theta + \sigma_\theta \cdot \epsilon,\ \epsilon \sim \mathcal{N}(0, 1)
$$

VAE 和某些 RL 算法（SAC）中使用；Transformer 中较少直接在训练中使用，但在理解探索-利用策略时有用。

### 1.2.2 从 MLE 到 Cross-Entropy 到 PPL

这是 LLM 训练中最重要的推导链：

**Step 1 — MLE**：语言建模的目标是最大化数据似然：

$$
\theta^* = \arg\max_\theta \prod_{(x_1, ..., x_N)} P(x_1, ..., x_N; \theta)
$$

**Step 2 — 负对数似然（NLL）**：取对数并将乘积转化为求和，再加负号转为最小化：

$$
\mathcal{L}(\theta) = -\frac{1}{N} \sum_{i=1}^N \log P(x_i | x_{\lt i})
$$

这正是 **Next Token Prediction（NTP）** 的交叉熵损失。

**Step 3 — 困惑度（Perplexity）**：对 NLL 取指数：

$$
\text{PPL} = \exp(\mathcal{L}(\theta)) = \exp\left(-\frac{1}{N} \sum_{i=1}^N \log P(x_i | x_{\lt i})\right)
$$

- **信息论含义**：PPL 是模型在平均意义上需要"猜多少次"才能猜对下一个 token
- **PPL = 100**：相当于模型在每个位置从 100 个等可能 token 中随机选
- **PPL = 10**：相当于从 10 个等可能 token 中选
- LLM 中最优 PPL 可低至 ~3（对应平均困惑约 3 个 token）

> 参考：Jurafsky & Martin, *Speech and Language Processing*, Ch. 3；Eli Bendersky, *Cross-Entropy, Negative Log-Likelihood, and Perplexity*.

### 1.2.3 KL 散度

**KL 散度**（Kullback-Leibler divergence）衡量分布 $P$ 与 $Q$ 之间的差异：

$$
D_{\text{KL}}(P \| Q) = \sum_{x} P(x) \log \frac{P(x)}{Q(x)}
$$

关键性质：

- **非对称**：$D_{\text{KL}}(P \| Q) \neq D_{\text{KL}}(Q \| P)$；前者是"用 Q 逼近 P 时损失的信息量"，后者反之
- **非负**：$D_{\text{KL}} \ge 0$，当且仅当 $P = Q$ 时为零
- **与交叉熵的关系**：$D_{\text{KL}}(P \| Q) = H(P, Q) - H(P)$，其中 $H(P, Q)$ 是交叉熵，$H(P)$ 是熵

**在 LLM 中的应用**：

| 场景 | KL 的角色 | 具体公式 |
|------|----------|---------|
| **RLHF（PPO）** | KL 惩罚项，防止模型偏离参考策略 | $\max \mathbb{E}[r] - \beta \cdot D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ |
| **DPO** | 隐式 KL 约束，通过偏好数据直接优化策略 | $\mathcal{L}_{\text{DPO}}$ 中嵌入 KL 项 |
| **知识蒸馏** | 让学生分布逼近教师分布 | $\mathcal{L}_{\text{KD}} = D_{\text{KL}}(p_{\text{teacher}} \| p_{\text{student}})$ |
| **MoE 负载均衡** | 鼓励专家路由均匀分布 | 辅助损失中隐含均匀 KL 散度 |

### 1.2.4 Monte Carlo 与重要性采样

**Monte Carlo 估计**：用样本均值近似期望：

$$
\mathbb{E}_{x \sim p}[f(x)] \approx \frac{1}{N} \sum_{i=1}^N f(x_i), \quad x_i \sim p(x)
$$

**重要性采样（Importance Sampling）**：当无法从 $p$ 直接采样时，从易采样的 $q$ 获得样本后加权校正：

$$
\mathbb{E}_{x \sim p}[f(x)] = \mathbb{E}_{x \sim q}\left[ \frac{p(x)}{q(x)} f(x) \right] \approx \frac{1}{N} \sum_{i=1}^N \frac{p(x_i)}{q(x_i)} f(x_i)
$$

其中 $\frac{p(x)}{q(x)}$ 称为**重要性权重**（IS ratio）。

**PPO 中的应用**：旧策略 $\pi_{\theta_{\text{old}}}$ 生成的样本用于更新新策略 $\pi_\theta$，通过 IS ratio $\frac{\pi_\theta(y|x)}{\pi_{\theta_{\text{old}}}(y|x)}$ 校正分布偏移。为了稳定训练，PPO 用 clip 限制 IS ratio 的范围（$[1-\epsilon, 1+\epsilon]$），防止单步更新过大。

> 参考：Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.

---

## 1.3 信息论

### 1.3.1 熵与互信息

**Shannon 熵**：度量随机变量 $X$ 的不确定性：

$$
H(X) = -\sum_{x} P(x) \log P(x)
$$

- 均匀分布熵最大（最不确定）
- 确定性分布熵为零

**交叉熵**：度量用 $Q$ 近似 $P$ 时的不确定性：

$$
H(P, Q) = -\sum_{x} P(x) \log Q(x)
$$

**互信息**：度量两个变量的依赖程度：

$$
I(X; Y) = H(X) - H(X|Y) = D_{\text{KL}}(P(X, Y) \| P(X)P(Y))
$$

**在 LLM 中的应用**：

- **PPL = $\exp(H(P, Q))$**：交叉熵的指数形式，直接来自信息论
- **数据配比**：理论上最优数据配比应使各领域数据互信息互补，但实践中依赖实验调参
- **Token 编码效率**：BPE 分词器的目标是通过子词分解降低序列熵——高频词保留为整体，低频词拆为子词单元

### 1.3.2 编码与 Tokenization 的信息论视角

BPE（Byte Pair Encoding）从信息论角度看是一种**对非均匀分布的符号序列进行最优编码的尝试**：

- 字符级编码：序列长但词表小，熵率（entropy rate）低
- 词级编码：序列短但词表巨大且稀疏，Zipf 分布导致罕见词编码效率极低
- 子词级编码（BPE / Unigram / WordPiece）：折中方案，在序列长度和词表大小间取 Pareto 最优

**Shannon 编码定理**的启示：给定符号分布，最优编码的期望长度接近熵 $H$。BPE 在统计上近似实现了这一目标——高频符号用短编码（保留为单个 token），低频符号用长编码（拆为多个子词）。

---

## 1.4 最优化

### 1.4.1 一阶优化算法

LLM 训练几乎全部使用**一阶优化器**（只使用梯度，不计算 Hessian）：

| 优化器 | 更新规则 | 关键特性 | LLM 中的使用 |
|--------|---------|---------|-------------|
| **SGD** | $\theta_{t+1} = \theta_t - \eta g_t$ | 最简单，收敛慢 | 几乎不用 |
| **Momentum** | $v_t = \gamma v_{t-1} + \eta g_t$ | 积累历史梯度方向，穿越平坦区域 | 某些蒸馏场景 |
| **Adam** | $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$ | 自适应学习率 + 动量 | LLaMA 1 |
| | $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$ | 对每个参数独立调整 LR | |
| **AdamW** | Adam + **解耦权重衰减** | 权重衰减不参与自适应梯度缩放 | **几乎所有现代 LLM 的首选** |

**AdamW 的改进**（Loshchilov & Hutter, ICLR 2019）：

原版 Adam 的权重衰减项 $-\lambda \theta_t$ 被混合在梯度中，导致自适应 LR 对权重衰减也会调整——这会破坏正则化效果。AdamW 将权重衰减**从梯度计算中分离**，在参数更新后直接执行：

$$
\theta_{t+1} = \theta_t - \eta_t \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} \right) - \eta_t \lambda \theta_t
$$

实践中，LLM 预训练的 AdamW 超参通常是 $\beta_1 = 0.9, \beta_2 = 0.95, \epsilon = 1e-8$，权重衰减约 0.1。

### 1.4.2 学习率调度

**Cosine Decay with Warmup**（Loshchilov & Hutter, SGDR, ICLR 2017）：

$$
\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{t - T_w}{T - T_w} \pi\right)\right)
$$

其中 $T_w$ 是 warmup 步数（通常 2000-5000），$T$ 是总训练步数。

- Warmup 期间 LR 线性从 $\eta_{\min}$ 升到 $\eta_{\max}$，帮助模型进入稳定的损失景观
- Cosine 阶段 LR 平滑下降，比 Step decay 更柔和的探索-收敛平衡
- **WSD 调度**（LLaMA 3 采用）：Warmup → Stable（恒 LR）→ Decay（cosine 衰减到 0）——在 Stable 阶段可以随时停止并评估，不必事先确定总步数

### 1.4.3 损失景观

**凸 vs 非凸**：神经网络的损失函数在参数空间极高度非凸，存在大量**鞍点**（saddle point，一阶导为零且 Hessian 有正有负）和局部极小值。

**平坦最小值的假设**（Flat Minima Hypothesis）：

- 处于平坦谷底的解泛化更好（对参数扰动不敏感）
- 处于尖锐谷底的解对量化、剪枝等压缩操作更脆弱
- Adam 的自适应 LR 倾向于收敛到平坦区域
- 这一性质直接关联到**Loss Spike 恢复**：当训练出现 loss spike 时，模型可能跳出了平坦区域，需要降低 LR 回到稳定状态

### 1.4.4 约束优化与 KL 约束

**Lagrange 乘数法**：求解带约束的优化问题：

$$
\min_x f(x) \quad \text{s.t.} \quad g(x) = 0 \quad \Rightarrow \quad \mathcal{L}(x, \lambda) = f(x) + \lambda g(x)
$$

**RLHF 中的 KL 约束**（InstructGPT, 2022）：

RLHF 将"最大化奖励"和"不要偏离参考策略太远"建模为约束优化问题：

$$
\max_{\pi_\theta} \mathbb{E}_{y \sim \pi_\theta}[r(x, y)] \quad \text{s.t.} \quad D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \lt \delta
$$

通过 Lagrange 松弛转化为无约束形式：

$$
\max_{\pi_\theta} \mathbb{E}_{y \sim \pi_\theta}[r(x, y)] - \beta \cdot D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})
$$

其中 $\beta$ 是 Lagrange 乘数（超参），控制对齐强度与生成多样性之间的权衡。

**DPO**（Rafailov et al., 2023）更进一步：证明了该 KL 约束问题有解析解，可以绕开显式 Reward Model，直接从偏好数据优化策略。

---

## 1.5 微积分选讲

### 1.5.1 链式法则与反向传播

反向传播是链式法则在计算图上的递归应用：

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial x}
$$

现代自动微分（Autograd）将模型表示为**有向无环图（DAG）**：
- **Forward**：从输入到输出，每个节点保存输出值和局部梯度函数
- **Backward**：从损失反向传播，调用每个节点的梯度函数，逐层累加梯度

**梯度流的关键观察**：

- **梯度消失**：深层网络中，连续矩阵乘法的谱范数 < 1 导致梯度指数衰减 → Pre-LN、Residual Connection 缓解
- **梯度爆炸**：谱范数 > 1 导致梯度指数增长 → 梯度裁剪（Gradient Clipping）限制梯度的 L2 范数

### 1.5.2 Softmax 梯度

Softmax 函数：$p_j = \frac{e^{z_j}}{\sum_k e^{z_k}}$

其 Jacobian 矩阵为：

$$
\frac{\partial p_j}{\partial z_i} = p_j (\delta_{ij} - p_i)
$$

其中 $\delta_{ij}$ 是 Kronecker delta（$i=j$ 时为 1，否则为 0）。

**Log-Softmax 技巧**：实际中更多计算 $\log p_j$ 的梯度：

$$
\frac{\partial \log p_j}{\partial z_i} = \delta_{ij} - p_i
$$

这比直接计算 softmax 的 Jacobian 简单得多，且数值上更稳定——这就是 CrossEntropyLoss 内部使用 `log_softmax + NLLLoss` 而非 `softmax + log + NLLLoss` 的原因。

### 1.5.3 Taylor 展开与量化

$$
f(x + \Delta x) = f(x) + f'(x) \Delta x + \frac{1}{2} f''(x) (\Delta x)^2 + O((\Delta x)^3)
$$

**在模型量化中的应用**：

- **一阶近似**：量化误差 $\Delta W$ 对输出的影响 $\approx \frac{\partial L}{\partial W} \cdot \Delta W$——梯度小的权重可以用更低精度
- **二阶近似**：更精确的量化误差分析，GPTQ 等算法使用 Hessian 矩阵（二阶导）指导量化
- **Round-to-Nearest vs Stochastic Rounding**：由 Taylor 展开可知，随机舍入在期望上无偏（期望值等于原始值），这对累积运算（如梯度累积）很重要

---

## 参考来源

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al., NeurIPS 2017. [1.1.4 注意力中的线性代数]
- [Decoupled Weight Decay Regularization (AdamW)](https://arxiv.org/abs/1711.05101) — Loshchilov & Hutter, ICLR 2019. [1.4.1 AdamW]
- [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983) — Loshchilov & Hutter, ICLR 2017. [1.4.2 Cosine Decay]
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) — Schulman et al., 2017. [1.2.4 重要性采样]
- [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155) — Ouyang et al., NeurIPS 2022. [1.4.4 KL 约束]
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) — Rafailov et al., NeurIPS 2023. [1.4.4 DPO 解析解]
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — Hu et al., ICLR 2022. [1.1.2 低秩近似]
- [DeepSeek-V2: Multi-Head Latent Attention](https://arxiv.org/abs/2405.04434) — DeepSeek-AI, 2024. [1.1.2 MLA 低秩压缩]
- [Speech and Language Processing (3rd ed.)](https://web.stanford.edu/~jurafsky/slp3/) — Jurafsky & Martin. [1.2.2 MLE → CE → PPL]
- [Cross-Entropy, Negative Log-Likelihood, and Perplexity](https://eli.thegreenplace.net/2020/cross-entropy-negative-log-likelihood-and-perplexity/) — Eli Bendersky. [1.2.2 PPL 推导]
- [The Softmax Function and Its Derivative](https://eli.thegreenplace.net/2016/the-softmax-function-and-its-derivative/) — Eli Bendersky. [1.5.2 Softmax 梯度]
- [Deep Learning](https://www.deeplearningbook.org/) — Goodfellow, Bengio & Courville, MIT Press 2016. [全书参考]
