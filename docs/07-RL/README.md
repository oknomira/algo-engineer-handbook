# 07 强化学习（RL）

> 大模型对齐的强化学习方法：从 RLHF 到 OPD+ 的完整演进。

---

## 7.1 为什么 LLM 需要强化学习？

预训练（Pretrain）和指令微调（SFT）之后，模型学会了语言能力和指令跟随，但仍然存在三个关键问题：

1. **与人类偏好不对齐**：模型可能生成语法正确但有害、有偏见或不符合用户意图的内容
2. **缺乏长期目标优化**：SFT 只优化下一个 token 的交叉熵损失，无法优化"整个回答是否让用户满意"这类长期目标
3. **输出同质化**：SFT 倾向于将模型坍缩到训练数据中的"平均"回答，缺乏多样性和创造性

强化学习（Reinforcement Learning, RL）通过将人类偏好或可验证规则建模为奖励信号，使模型能够在生成空间中探索，并优化那些产生高奖励的生成策略。

### RL 对齐的核心公式

$$\max_{\pi_\theta} \mathbb{E}_{y \sim \pi_\theta(\cdot|x)} [r(x, y)] - \beta \cdot D_{\text{KL}}(\pi_\theta || \pi_{\text{ref}})$$

其中：
- $\pi_\theta$：当前策略（正在训练的模型）
- $\pi_{\text{ref}}$：参考策略（通常是 SFT 后的模型，冻结）
- $r(x, y)$：对输入 $x$ 的生成 $y$ 的奖励
- $D_{\text{KL}}$：KL 散度惩罚，防止模型偏离参考策略太远（保持语言能力）
- $\beta$：KL 惩罚系数

这个公式是几乎所有 RL 对齐方法的共同基础，区别在于如何定义和优化 $r(x, y)$。

---

## 7.2 RLHF（Reinforcement Learning from Human Feedback）

RLHF 是最早被广泛验证的对齐范式，由 OpenAI 在 InstructGPT 中系统化（Ouyang et al., 2022），此后被 LLaMA 2、Claude 等模型采用。

### 7.2.1 RLHF 的三阶段流程

```
Stage 1: SFT → 指令微调基座模型
Stage 2: 训练 Reward Model (RM)
  - 收集人类对比标注 (y_w > y_l)
  - 训练 RM 预测人类偏好
Stage 3: PPO 优化
  - 用 RM 作为奖励信号
  - 优化策略 π_θ 以最大化奖励
  - KL 惩罚约束防止模式崩塌
```

**阶段一：SFT（略，详见第 06 章）**

**阶段二：训练 Reward Model**

Reward Model（RM）是一个与基座模型架构相同但去掉 LM Head 的分类器，输入一个回答，输出一个标量奖励值。

训练数据形式为 $(x, y_w, y_l)$，其中 $y_w$ 是人类偏好的回答（winner），$y_l$ 是较差的回答（loser）。使用 Bradley-Terry 偏好模型：

$$p(y_w \succ y_l | x) = \frac{\exp(r(x, y_w))}{\exp(r(x, y_w)) + \exp(r(x, y_l))} = \sigma(r(x, y_w) - r(x, y_l))$$

损失函数为负对数似然：

$$\mathcal{L}_{\text{RM}} = -\mathbb{E}_{(x, y_w, y_l)} [\log \sigma(r(x, y_w) - r(x, y_l))]$$

RM 的参数量通常与基座模型相同或略小（如 6B RM 用于 175B 基座模型），因为偏好判断本身也需要深层理解。

**阶段三：PPO 优化**

将 RM 作为奖励信号，使用 PPO 算法优化策略模型。详见下一节。

### 7.2.2 RLHF 的挑战

- **训练成本极高**：需要训练和维护一个与基座模型规模相当的 RM
- **Reward Hacking**：策略学会利用 RM 的漏洞获得高分而非真正改进（例如生成更长更啰嗦的回答）
- **偏好标注困难**：人类标注者之间一致性低，且难以标注复杂推理任务
- **RM 分布外泛化**：策略生成的样本可能超出 RM 训练数据的分布，导致奖励信号不可靠

（参考：Ouyang et al., 2022, "Training language models to follow instructions with human feedback" [2203.02155]）

---

## 7.3 PPO（Proximal Policy Optimization）

PPO（Schulman et al., 2017）是 RLHF Stage 3 的标准算法，源自经典强化学习领域，被引入 LLM 对齐后成为事实标准。

### 7.3.1 PPO 核心公式

在 LLM 场景下，PPO 的优化目标为：

$$\mathcal{L}_{\text{PPO}}(\theta) = \mathbb{E}_{(x, y) \sim \pi_{\theta_{\text{old}}}} \left[ \min\left( \frac{\pi_\theta(y|x)}{\pi_{\theta_{\text{old}}}(y|x)} \hat{A}, \text{clip}\left(\frac{\pi_\theta(y|x)}{\pi_{\theta_{\text{old}}}(y|x)}, 1-\epsilon, 1+\epsilon\right) \hat{A} \right) \right]$$

其中：
- $\frac{\pi_\theta}{\pi_{\theta_{\text{old}}}}$：重要性采样比率，衡量新旧策略对同一 token 的概率比
- $\hat{A}$：优势函数（Advantage），由 GAE（Generalized Advantage Estimation）从 RM 奖励 + Value Model 估计
- $\epsilon$：裁剪阈值（通常 0.2），防止单步更新过大导致训练崩溃

### 7.3.2 关键的辅助组件

**Value Model（Critic）**：与策略模型并行的价值网络，用于估计状态的价值 $V(s)$，帮助计算 Advantage。这也是 PPO 在 LLM 场景的高开销来源之一。

**KL 惩罚**：PPO 的目标函数中加入 KL 散度惩罚项，防止策略偏离参考模型太远：

$$\mathcal{L}_{\text{full}} = \mathcal{L}_{\text{PPO}} - \beta \cdot D_{\text{KL}}(\pi_\theta || \pi_{\text{ref}})$$

**PPO 的完整损失函数**（OpenAI 的 InstructGPT 配方）：

$$\mathcal{L}(\theta) = \mathcal{L}_{\text{PPO}} - \beta \cdot D_{\text{KL}} + \mathcal{L}_{\text{pretrain}}$$

其中 $\mathcal{L}_{\text{pretrain}}$ 是保留的预训练损失，用于防止灾难性遗忘。

### 7.3.3 PPO 的优缺点

| 优势 | 劣势 |
|------|------|
| 理论基础扎实，广泛验证 | 需要同时维护 4 个模型（策略、参考、RM、Value） |
| Advantage 估计更精确 | 训练不稳定，超参数敏感 |
| 支持连续型 reward | 计算开销大 |
| 可通过 KL 约束控制更新幅度 | Value Model 训练本身就有挑战 |

（参考：Schulman et al., 2017, "Proximal Policy Optimization Algorithms" [1707.06347]）

---

## 7.4 DPO（Direct Preference Optimization）

DPO（Rafailov et al., 2023）通过数学推导，将 RLHF 的偏好优化问题**从"先学 RM 再 PPO"两个阶段简化为一个闭环**。

### 7.4.1 核心洞察

DPO 的关键洞察是：在 Bradley-Terry 偏好模型 + KL 约束的框架下，最优策略 $\pi^*$ 与奖励函数 $r(x, y)$ 之间存在闭式解：

$$r(x, y) = \beta \cdot \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \cdot Z(x)$$

代入 Bradley-Terry 模型后，$Z(x)$ 抵消，直接得到偏好概率关于策略的表达式：

$$p(y_w \succ y_l | x) = \sigma \left( \beta \cdot \log \frac{\pi^*(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \cdot \log \frac{\pi^*(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right)$$

### 7.4.2 DPO 损失函数

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \cdot \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \cdot \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]$$

### 7.4.3 DPO vs PPO

| 维度 | PPO | DPO |
|------|-----|-----|
| 所需模型 | 策略 + 参考 + RM + Value（4 个） | 策略 + 参考（2 个） |
| 训练稳定性 | 低，超参数敏感 | 高，更简单 |
| 数据需求 | 可在线采样，reward 是连续的 | 需要静态偏好数据对 |
| **Off-policy** | 否（需要 on-policy 采样） | **是（可直接用静态数据集）** |
| 计算开销 | 高 | 低 |

**DPO 的局限**：
- **Off-policy 偏差**：依赖静态偏好数据集，无法通过当前策略的探索来改进
- **不适用于 verifiable reward**：DPO 的输出是偏好概率，无法直接优化"答案是否正确"这种二元可验证信号
- **对数据质量敏感**：偏好数据中的噪声会直接传递到策略更新中

（参考：Rafailov et al., 2023, "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" [2305.18290]）

---

## 7.5 GRPO（Group Relative Policy Optimization）

GRPO 由 DeepSeek 团队提出，是 DeepSeek-R1（DeepSeek-AI, 2025）训练的核心算法。GRPO 在 PPO 的基础上做了关键简化：**去掉 Value Model（Critic）**，改用组内（group）采样的相对奖励来估计 Advantage。

### 7.5.1 GRPO 核心思想

对于每个 prompt $x$，GRPO 从旧策略 $\pi_{\theta_{\text{old}}}$ 采样一组输出 $\{y_1, y_2, ..., y_G\}$，然后计算组内 Advantage：

$$\hat{A}_i = \frac{r(x, y_i) - \mu_{\text{group}}}{\sigma_{\text{group}}}$$

其中：
- $\mu_{\text{group}} = \frac{1}{G} \sum_{j=1}^G r(x, y_j)$
- $\sigma_{\text{group}} = \sqrt{\frac{1}{G} \sum_{j=1}^G (r(x, y_j) - \mu_{\text{group}})^2}$

然后使用标准策略梯度（类似 PPO 但去掉 Value Model）：

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^G \left[ \min\left( \frac{\pi_\theta(y_i|x)}{\pi_{\theta_{\text{old}}}(y_i|x)} \hat{A}_i, \text{clip}(...) \hat{A}_i \right) - \beta \cdot D_{\text{KL}}(\pi_\theta || \pi_{\text{ref}}) \right]$$

### 7.5.2 GRPO 的优势

- **无 Value Model**：显著降低计算和内存开销，训练管线更简洁
- **无需 RM**：当使用可验证奖励（verifiable reward，如数学答案正确性）时，RL 训练完全不需要训练 reward model
- **DeepSeek-R1 的成功验证**：证明了纯 RL（无需 SFT 冷启动）也能激发推理能力

### 7.5.3 GRPO 的局限性 ⚠️

GRPO 虽然简洁高效，但近期研究揭示了一系列重要局限：

**① Advantage Collapse（优势坍缩）**

当组内输出的奖励高度同质化（例如所有回答质量相似或都正确/都错误）时，组内归一化会导致所有 Advantage 趋近于零，梯度随之消失。这在推理任务中尤其常见：

> "We have identified advantage collapse, a failure mode in GRPO where homogeneous within-group rewards cause vanishing gradients."
> — "Advantage Collapse in Group Relative Policy Optimization", [2605.21125]

**② Reward Hacking 倾向**

GRPO 的 Advantage 估计对高方差奖励函数存在偏置，比 PPO + Value Model 的 Advantage 更容易被 reward hacking 利用：

> "The advantage function of GRPO is biased toward reward functions with high variance. This makes the algorithm susceptible to reward-hacking."
> — MO-GRPO, [2509.22047]

**③ 组大小敏感**

GRPO 的效果高度依赖组大小 $G$：
- $G$ 太小：Advantage 估计方差大，训练不稳定
- $G$ 太大：计算开销线性增长，且难以区分细粒度差异

实践中 $G$ 通常需要精细调参，不同任务最优 $G$ 可能差异很大。

**④ KL 约束方式差异**

| 与 PPO 不同，GRPO 将 KL 散度直接作为惩罚项从损失中减去，而非通过 Advantage 间接约束。这可能导致 KL 和 RL 目标之间的交互更复杂，需要更精细的 $\beta$ 调度策略。

**⑤ 长轨迹任务中的 credit assignment 困难**

GRPO 的核心假设是"组内比较能消除奖励噪声"——这在短输出（如数学题的最终答案）中成立，但在**长轨迹任务**（long-trajectory tasks）中面临根本性挑战：

- **Code Agent 场景**：一个 agent 可能经历"读取问题 → 搜索文档 → 写代码 → 运行测试 → 调试 → 最终提交"等数十步中间步骤。不同的 rollout 可能最终都通过测试（结果一致），但中间路径差异极大
- **奖励信号的稀疏性与同质性并存**：最终奖励是二元或标量的（pass/fail、分数），无法区分"路径 A 更优雅、bug 更少"与"路径 B 侥幸通过但中间步骤混乱"
- **组内比较失效**：当组内多数 rollout 都正确（或都错误）时，组内归一化抹平了路径质量的差异，Advantage 趋近于零

**与 Advantage Collapse 的关系**：长轨迹场景下的问题比简单的 Advantage Collapse 更深刻。Advantage Collapse 是"奖励值相同"，而长轨迹的问题是"**路径不同但总奖励相同**"——即便奖励值有差异，也难以将 credit 准确分配到具体的中间步骤上。

**最近的研究发现**：

> "While GRPO was designed for outcome-level rewards, new research reveals that it is mathematically equivalent to a PRM-aware objective under certain assumptions. This discovery implies that GRPO implicitly performs process-level credit assignment in reasoning tasks."
> — "GRPO is Secretly a Process Reward Model", [2509.21154]

这意味着 GRPO 在合适的假设下**隐含地等价于过程奖励模型**。但对于需要多步工具调用的 agent 任务，这种隐含的 credit assignment 是否足够可靠，目前尚无定论。行业正在探索显式的 Process Reward Model（PRM）来解决这个缺口。

（相关参考："GRPO is Secretly a Process Reward Model" [2509.21154]；"From Reasoning to Agentic: Credit Assignment in Reinforcement Learning" [2604.09459]）

**⑥ 可验证奖励的依赖**

GRPO 最佳效果依赖于可验证奖励（verifiable reward，如数学答案匹配）。对于需要主观判断的开放式任务（写作、创意生成），GRPO 的优势不显著，仍然需要 RM 或人工评判。

### 7.5.4 改进方向

针对这些局限，社区提出了若干改进：

| 方法 | 针对问题 | 思路 |
|------|---------|------|
| **MO-GRPO** | Reward Hacking | 多目标优化，降低高方差 reward 的权重 |
| **GVPO** (Group Variance Policy Optimization) | Advantage 偏差 | 保证唯一最优解，修正 KL 约束 |
| **DR-GRPO** | Advantage Collapse | 多样化组内采样策略 |
| **PRM (Process Reward Model)** | 长轨迹 credit assignment | 为中间步骤提供显式奖励信号，CodePRM 使用执行反馈 |
| 增大 $G$ + reward 归一化 | 高方差 + 坍缩 | 工程实践层面的缓解策略 |

（参考：DeepSeek-AI, 2025, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" [2501.12948]；"Advantage Collapse in Group Relative Policy Optimization" [2605.21125]；MO-GRPO [2509.22047]）

---

## 7.6 OPD 与 OPD+（On-Policy Distillation）

OPD（On-Policy Distillation）是 2025-2026 年兴起的新对齐范式，定位在 DPO（off-policy）和 PPO（需 RM 和 Value Model）之间。

### 7.6.1 核心思想

OPD 使用**学生模型自身生成的 rollout**（on-policy）进行训练，但奖励信号来自**教师模型**的评分，而非单独的 RM：

```
学生模型 π_θ 对 prompt x 生成回答 y
     ↓
教师模型 π_teacher 评估 y 的质量（如对数似然、奖励分数）
     ↓
基于 f-divergence 的优化目标更新学生模型
```

### 7.6.2 OPD 的定位

| 维度 | DPO | OPD | PPO |
|------|-----|-----|-----|
| 采样策略 | Off-policy | **On-policy** | On-policy |
| RM 需求 | 不需要 | **不需要**（教师替代） | 需要 |
| Value Model | 不需要 | **不需要** | 需要 |
| 数据需求 | 静态偏好对 | 只需教师模型 | RM + 偏好数据 |
| 计算开销 | 低 | 中 | 高 |

OPD 在以下场景尤其有吸引力：
- 你有一个更强的教师模型（如 GPT-4、Claude），想将其能力蒸馏给学生模型
- 你不希望训练和维护一个单独的 RM

### 7.6.3 OPD+：修正的 Advantage 估计

OPD+（2026）发现 OPD 存在一个根本性设计缺陷：**stop-gradient 操作导致 Advantage 估计偏置**。

**问题**：OPD 的目标函数包含 $\log \pi_\theta(y|x)$ 和 $\log \pi_{\text{teacher}}(y|x)$ 的差异项。为了稳定训练，原 OPD 对 $\pi_\theta$ 的部分梯度做了 stop-gradient。OPD+ 证明这会导致 reward 目标的估计有偏，产生错误梯度方向。

**修正**：
- 移除 stop-gradient，允许梯度通过完整路径传播
- 重新设计 f-divergence 框架，保证梯度的无偏估计

**效果**：
- 在标准 benchmarks 上超过原始 OPD
- 与 KL baseline 方法相比表现更好

（参考："A Survey of On-Policy Distillation for Large Language Models" [2604.00626]；OPD+ [2606.01039]）

---

## 7.7 对齐方法全景对比

| 维度 | PPO | DPO | GRPO | OPD+ |
|------|-----|-----|------|------|
| 提出年份 | 2017/2022(RotHF) | 2023 | 2024/2025 | 2025/2026 |
| 是否需要 RM | ✅ 是 | ❌ 否 | ❌ 否（可用可验证奖励） | ❌ 否（用教师模型替代） |
| 是否需要 Value Model | ✅ 是 | ❌ 否 | ❌ 否（用组内归一化替代） | ❌ 否 |
| On/Off-policy | On-policy | Off-policy | On-policy | On-policy |
| 训练稳定性 | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| 推理任务适用 | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| 创意任务适用 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| 计算开销 | 高 | 低 | 中 | 中 |
| 主要使用者 | InstructGPT, LLaMA 2 | Zephyr, Intel NeuralChat | **DeepSeek-R1** | 前沿实验室(2026) |

### 如何选择

1. **有算力 + 需要最高质量（创意/写作类）** → PPO（RLHF 完整管线）
2. **只有静态偏好数据，想快速迭代** → DPO
3. **目标是推理/数学/代码（可验证奖励）+ 想简化管线** → GRPO
4. **有一个强教师模型想蒸馏** → OPD+
5. **预算有限但追求稳定** → DPO + 高质量数据
6. **MoE 模型的对齐** → 见 §7.8 MoE 与 RL 的特殊考量

---

## 7.8 MoE 与 RL 的特殊考量

MoE（Mixture-of-Experts）模型的 RL 对齐引入了一个独特的挑战维度——**路由稳定性和训练-推理一致性**。这些问题在密集模型中不存在，但对 MoE + RL 的效果有决定性影响。

### 7.8.1 MoE + RL 的三大挑战

**① 训练-推理路由不一致**

在 MoE 中，训练阶段和推理阶段的路由选择可能存在系统性偏差。论文 "Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers" [2510.11370] 发现：

> "RL training can lead to routing collapse in MoE models. The routing mechanism often introduces instability, even leading to catastrophic RL training collapse."

原因：
- RL 训练中策略 $\pi_\theta$ 不断变化，导致路由分布大幅漂移
- 训练时使用的专家选择模式可能无法复现到推理阶段
- 同一输入在多次前向传播中可能产生不同的路由结果

**② RL 对路由分布的破坏**

经验观察：
- PPO/GRPO 训练后，MoE 模型的 **expert specialization**（专家特化程度）往往下降
- 路由倾向于坍缩到少数"万能"专家，失去 MoE 的技术优势（稀疏激活、知识分区）
- 与 SFT 类似，RL 的偏好优化目标与"专家各司其职"的原始目标存在张力

**③ 组内比较与路由噪声的耦合**

GRPO 的组内比较机制在 MoE 模型上存在特殊问题：
- 不同的路由选择 $\rightarrow$ 不同的专家激活组合 $\rightarrow$ 输出差异可能来自路由噪声而非内容质量
- 组内同质化问题（§7.5.3 ⑤）在 MoE 上被放大：同样正确的答案可能因路由不同而产生微小但无意义的输出差异

### 7.8.2 缓解策略

| 策略 | 方法 | 适用算法 |
|------|------|---------|
| **Router LR 衰减** | 在 RL 阶段将路由器的学习率设为极低或冻结 | PPO / GRPO |
| **路由蒸馏** | 从预训练模型蒸馏路由权重到 RL 模型的路由器 | 任何 RL 算法 |
| **路由一致性正则化** | 在损失函数中加入路由一致性的正则化项 | PPO / GRPO |
| **对齐训练和推理路由** | 修改路由算法确保训练/推理的专家选择一致 | 主要针对 GRPO |
| **固定路由 + 仅更新专家** | RL 阶段冻结 router，只更新 expert 参数 | 低资源场景 |

### 7.8.3 实践中如何取舍

- **小规模 MoE + 轻量 RL**（如 8×7B + DPO）：路由破坏风险低，无需特殊处理
- **大规模 MoE + PPO/GRPO**（如 DeepSeek-V3/R1 规模）：**必须**关注路由稳定
- **首选方案**：Router LR 设为主模型的 1/10 ~ 1/100 + 训练-推理路由一致性检查
- **终极方案**：路由蒸馏（在大量领域数据上先稳定路由，再做 RL）

（参考："Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers" [2510.11370]）

---

## 7.9 PRM（Process Reward Model / 过程奖励模型）

> 从结果监督到过程监督：让模型的每一步思考都得到精确的信用分配。

### 7.9.1 ORM vs PRM：为什么需要过程监督

奖励模型（Reward Model）在 RL 对齐中扮演着信用分配（credit assignment）的角色——它告诉策略网络"哪个输出更好"。根据监督的粒度，奖励模型可以分为两类：

| 维度 | ORM（Outcome Reward Model） | PRM（Process Reward Model） |
|------|----------------------------|----------------------------|
| 监督粒度 | 整个回答一个奖励值 | 每个中间步骤一个奖励值 |
| 信号形式 | $r(x, y) \in \mathbb{R}$ | $\{r(x, y_1), r(x, y_2), ..., r(x, y_K)\}$，$y_k$ 为第 $k$ 步 |
| 信用分配 | 粗粒度：无法区分哪步对还是错 | 细粒度：可以定位到具体错误的步骤 |
| 对推理任务 | 容易产生"正确答案但过程错误"的伪正反馈 | 强制正确推理过程 |
| 标注成本 | 低（只需标注最终答案好坏） | 高（需要标注每一步的正确性） |
| 代表工作 | InstructGPT RLHF | Let's Verify Step by Step (OpenAI 2023) |

**为什么 ORM 不够？** 对于数学推理、代码生成等多步骤任务，ORM 只评估最终结果。一个典型的例子：

> **问题**：如果 $x=3$，求 $2x^2 + 5$ 的值。
>
> 模型推理步骤：
> 1. 首先计算 $x^2 = 9$ ✓
> 2. 然后计算 $2 \cdot 9 = 18$ ✓
> 3. 最后 $18 + 5 = 22$ ✓
>
> $\Rightarrow$ 最终答案 22，ORM 给高奖励 ✓（正确）
>
> 但如果模型第 2 步算成 $2 \cdot 9 = 17$，最后一步居然写成 $17 + 5 = 22$——ORM 同样给高奖励，因为最终答案对了。
>
> **这就是 ORM 的致命缺陷**：它无法检测推理过程中的错误，反而会强化错误的推理习惯。

PRM 通过对每个步骤给出奖励，解决了这个问题：上述例子中，即使最终答案正确，PRM 会在第 2 步给出低分，从而引导模型学习正确的推理过程。

### 7.9.2 PRM 的形式化定义

令模型的完整生成为 $y = \{s_1, s_2, ..., s_K\}$，其中 $s_k$ 是第 $k$ 个推理步骤（通常以换行、自然段落或特殊分隔符如 `\n\n` 划分）。

PRM 是一个函数：

$$r_{\text{PRM}}(x, y) = \frac{1}{K} \sum_{k=1}^K R(s_k | x, s_{\lt k})$$

其中 $R(s_k | x, s_{\lt k}) \in [0, 1]$ 表示第 $k$ 步在给定问题 $x$ 和历史步骤 $s_{\lt k}$ 下的**正确性概率**。

更常用的形式是**步骤级 Advantage**：

$$\hat{A}_k = R(s_k | x, s_{\lt k}) - \text{baseline}_k$$

在集成到 RL 算法时，可以将 PRM 的步骤奖励转换为策略梯度中的 Advantage 信号。以下是两种主要集成方式：

**方式一：Token 级 Credit Assignment**

将步骤奖励均匀分配到该步骤的所有 token 上，然后在 PPO 中替代原有的奖励信号：

$$r_t = \frac{R(s_k | x, s_{\lt k})}{|s_k|} \quad \text{for } t \in \text{positions of } s_k$$

**方式二：Step-level Advantage 替代 Value Model**

GRPO 风格：用 PRM 评分作为组内排序的依据，直接构造 Advantage：

$$\hat{A}_i^{(k)} = \frac{R(s_k^{(i)} | x, s_{\lt k}^{(i)}) - \mu_{\text{group}}^{(k)}}{\sigma_{\text{group}}^{(k)}}$$

其中上标 $(i)$ 表示第 $i$ 个采样，$\mu_{\text{group}}^{(k)}$ 和 $\sigma_{\text{group}}^{(k)}$ 是 $G$ 个采样在第 $k$ 步的 PRM 评分均值和标准差。

### 7.9.3 PRM 训练数据构建

PRM 的训练数据由 `(x, {s_1, ..., s_K}, {l_1, ..., l_K})` 三元组构成，其中 $l_k \in \{0, 1\}$ 是第 $k$ 步的二元正确性标签。构建方法主要有三种：

**1. 人工标注（最准确，最昂贵）**

OpenAI 在 "Let's Verify Step by Step"（2023）中采用的方法：
- 对每个 MATH 问题的模型解答，逐步骤标注正确/错误
- 标注者遵循严格的质量控制流程，对模糊步骤进行二次审核
- 最终发布 PRM800K 数据集：约 800K 步骤级标注

**2. MCTS / MC 估计（自动标注，有噪声）**

通过蒙特卡洛搜索估计步骤的正确性概率：

$$R(s_k | x, s_{\lt k}) \approx \mathbb{E}_{s_{k+1:K} \sim \pi(\cdot | x, s_{\le k})} [\text{is correct}]$$

具体做法：
- 从当前步骤开始，让模型继续生成 $N$ 条完整推理路径
- 检查各路径的最终答案是否正确
- $R(s_k) = \frac{\text{正确路径数}}{N}$

代表工作：Math-Shepherd（Wang et al., 2024）、RLVF（Lightman et al., 2023 的自动变体）

**3. 错误步骤定位 + 自动标注**

利用"正确答案"和"错误答案"的对比来定位错误步骤：
- 给定 $x$，采样两条轨迹：一条导向正确答案，一条导向错误答案
- 在两条轨迹的交汇点中，找到第一个分叉步骤（模型在该步骤做出不同选择）
- 将分叉点之前的步骤标为正确，分叉点之后的步骤标为错误

### 7.9.4 PRM 训练方法

**分类式训练（最常用）**

将 PRM 建模为二分类器，预测每个步骤的正确性：

$$\mathcal{L}_{\text{PRM}} = -\sum_{k=1}^K \left[ l_k \log R(s_k) + (1 - l_k) \log(1 - R(s_k)) \right]$$

其中 $l_k \in \{0, 1\}$ 是步骤 $s_k$ 的正确性标签。

PRM 通常基于一个预训练语言模型（如 LLaMA、Qwen 系列），在最后一层加一个线性分类头：

$$R(s_k | x, s_{\lt k}) = \sigma(W \cdot h_k + b)$$

其中 $h_k$ 是第 $k$ 步最后一个 token 的隐藏状态，$\sigma$ 是 sigmoid 函数。

**对比式训练**

利用步骤间的相对偏好信号进行训练。如果步骤 $s_k$ 比 $s_j$ 更正确，则：

$$\mathcal{L}_{\text{contrast}} = -\log \frac{\exp(R(s_k))}{\exp(R(s_k)) + \exp(R(s_j))}$$

**生成式训练（PRM 内化到模型本身）**

不是训练一个外部奖励模型，而是让策略模型自己学会评估步骤正确性。例如在输出每个推理步骤后，模型 token 预测一个特殊的 `<CORRECT>` / `<WRONG>` 标记。这种方式省去了额外的 PRM 模型，但可能影响生成质量。

### 7.9.5 PRM + RL：三种集成范式

| 范式 | 描述 | 代表工作 | 优势 | 劣势 |
|------|------|---------|------|------|
| **Reward Shaping** | PRM 的步骤级奖励替代 ORM 的最终奖励，在 PPO 中作为 reward signal | Let's Verify Step by Step; Math-Shepherd | 细粒度指导，避免稀疏奖励 | 需要额外维护 PRM 模型 |
| **Guided Search** | 推理时（inference-time）用 PRM 做 Beam Search / Best-of-N 的评分函数 | OpenAI PRM; Qwen2.5-Math PRM | 推理时可用，无需训练 | 不改变策略自身，仅改善搜索 |
| **Self-Critic** | 策略模型自身生成步骤并评估步骤正确性，实现 Self-Play | AlphaMath; SPIN | 无需外部 RM | 自评可能存在偏差 |

**Reward Shaping 的数学形式**

在 PPO 中，PRM 提供的步骤级奖励直接替换（或加权组合）最终的 ORM 奖励：

$$\hat{R}_t = \alpha \cdot R_{\text{PRM}}(s_k) + (1 - \alpha) \cdot R_{\text{ORM}}(y) \quad \text{for } t \in s_k$$

实践中 $\alpha$ 通常取 $0.5$–$0.8$，优先保证过程正确性。

**Guided Search 示例（Best-of-N with PRM）**

```
对于每个 prompt x:
  1. 从 π_θ 采样 N 条完整推理路径 {y^(1), ..., y^(N)}
  2. 对每条路径 y^(i) = {s_1^(i), ..., s_K^(i)}:
     score(y^(i)) = min_k R_PRM(s_k^(i) | x, s_<k^(i))
                  // 最差步骤评分——确保没有错误步骤
  3. 选择 score 最高的路径作为最终输出
```

使用 `min` 聚合而非 `mean` 有直观意义：一条推理链的安全性与最弱一环相当。OpenAI 的实验表明 min-aggregation 比 mean-aggregation 在 MATH 上高出 3-5 个百分点。

### 7.9.6 代表工作与局限性

**代表工作**

| 工作 | 年份 | 核心贡献 |
|------|------|---------|
| Let's Verify Step by Step（OpenAI）| 2023 | 提出 PRM800K 数据集，证明 PRM 显著优于 ORM |
| Math-Shepherd | 2024 | 提出自动化 PRM 数据标注（MCTS 估计），无需人工 |
| OpenR（ETH / PKU）| 2024 | 开源 PRM 训练 + RL 集成框架 |
| Qwen2.5-Math PRM | 2024 | 发布 Qwen2.5-Math-PRM-72B，当前最强开源 PRM |
| DeepSeek-R1（隐含 PRM）| 2025 | 通过 GRPO + 可验证奖励实现隐式过程监督 |
| AlphaMath（Self-Play PRM）| 2024 | 将 PRM 与 MCTS 结合，实现自我改进 |
| SPIN（Self-Play Fine-Tuning）| 2024 | 模型即裁判：用自身判断作为奖励信号 |

**局限性 ⚠️**

1. **步骤划分标准不统一**：什么是"一步"？按换行、按句子、还是按语义块？不同的划分方式会导致不同的 PRM 行为。
2. **标注噪声**：自动标注方法（MCTS 估计）会产生假阳性——一个步骤在 MCTS 中看似正确是因为后续路径碰巧纠错了，而非该步骤本身正确。
3. **泛化性不足**：在数学推理上训练的 PRM 迁移到代码、逻辑推理等领域的表现明显下降。领域特化的 PRM 是目前的主流。
4. **计算开销**：PRM 需要对每个步骤做一次前向推理，推理时开销是 ORM 的 $K$ 倍（$K$ 为步数）。Flash PRM 等方案通过一次性编码 + 步骤级分类头来降低开销。
5. **PRM 自身的对抗鲁棒性**：模型可能学会生成"看起来正确"的步骤来欺骗 PRM，而非真正改进推理过程。这与 GRPO 中的 reward hacking 类似。

（参考：Lightman et al., 2023 "Let's Verify Step by Step" [2305.20050]; Wang et al., 2024 "Math-Shepherd" [2312.08935]; Luo et al., 2024 "OpenR" [2410.13742]; Qwen Team, 2024 "Qwen2.5-Math" [2409.12122]; DeepSeek-AI, 2025 "DeepSeek-R1" [2501.12948]; Chen et al., 2024 "AlphaMath" [2405.03548]; Chen et al., 2024 "SPIN" [2404.00635]）

---

## 参考来源

- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) — Ouyang et al., NeurIPS 2022 (InstructGPT). [Used for: §7.1, §7.2]
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) — Schulman et al., 2017. [Used for: §7.3]
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) — Rafailov et al., NeurIPS 2023. [Used for: §7.4]
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) — DeepSeek-AI, 2025. [Used for: §7.5]
- [Advantage Collapse in Group Relative Policy Optimization](https://arxiv.org/abs/2605.21125) — 2025. [Used for: §7.5.3]
- [MO-GRPO: Mitigating Reward Hacking of Group Relative Policy Optimization](https://arxiv.org/abs/2509.22047) — 2025. [Used for: §7.5.3]
- [GRPO is Secretly a Process Reward Model](https://arxiv.org/abs/2509.21154) — 2025. [Used for: §7.5.3, §7.9]
- [From Reasoning to Agentic: Credit Assignment in Reinforcement Learning](https://arxiv.org/abs/2604.09459) — 2025. [Used for: §7.5.3]
- [A Survey of On-Policy Distillation for Large Language Models](https://arxiv.org/abs/2604.00626) — 2025. [Used for: §7.6]
- [OPD+: Rethinking the Advantage Design for On-Policy Distillation](https://arxiv.org/abs/2606.01039) — 2026. [Used for: §7.6.3]
- [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288) — Touvron et al., 2023. [Used for: §7.2 (RLHF practical case)]
- [GVPO: Group Variance Policy Optimization](https://openreview.net/forum?id=cCYUFaR6En) — 2025. [Used for: §7.5.4]
- [Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370) — 2025. [Used for: §7.8]
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) — Lightman et al., 2023 (OpenAI PRM). [Used for: §7.9]
- [Math-Shepherd: Verify and Reinforce LLMs Step-by-Step without Human Annotations](https://arxiv.org/abs/2312.08935) — Wang et al., 2024. [Used for: §7.9]
- [OpenR: An Open Source Framework for Advanced Math Reasoning with Process Rewards](https://arxiv.org/abs/2410.13742) — Luo et al., 2024. [Used for: §7.9]
- [Qwen2.5-Math: Open Mathematical Language Models](https://arxiv.org/abs/2409.12122) — Qwen Team, 2024. [Used for: §7.9]
- [AlphaMath: Process Reward Model for Mathematical Reasoning](https://arxiv.org/abs/2405.03548) — Chen et al., 2024. [Used for: §7.9]
- [SPIN: Self-Play Fine-Tuning Makes Language Models Better](https://arxiv.org/abs/2404.00635) — Chen et al., 2024. [Used for: §7.9]
