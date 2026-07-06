# 08 大规模分布式训练

> 从单卡到千卡集群：并行策略、通信优化与 MoE 分布式训练的特殊挑战。

---

## 8.1 为什么需要分布式训练

大模型训练面临两项根本性约束：

1. **显存天花板**：一张 H100（80GB）只能放下约 40B 参数的模型（以 BF16 计）。70B 模型需要至少 2 张，1T 模型需要数十张
2. **训练速度**：单卡训练 70B 模型到收敛需要数年时间。分布式训练通过并行化将时间压缩到数周甚至数天

分布式训练的三种基本动机：

| 动机 | 问题 | 解决方案 |
|------|------|---------|
| **模型放不下** | 单卡显存 < 模型参数 | 模型并行（TP/PP/EP） |
| **Batch 放不下** | 单卡无法容纳目标 batch size | 数据并行（DP/ZeRO/FSDP） |
| **训练太慢** | 单卡算力有限 | 数据并行 + 模型并行组合 |

---

## 8.2 数据并行（Data Parallelism）

### 8.2.1 DDP 原理

DDP（Distributed Data Parallel）是最基础的分布式策略：

1. 每张 GPU 持有**完整的模型副本**
2. 每张 GPU 处理一个 micro-batch
3. 前向 + 反向计算完成后，通过 **all-reduce** 同步梯度
4. 每张 GPU 用同步后的梯度更新本地模型

```
GPU 0: [batch_0] → 前向 → 反向 → 梯度 all-reduce → 更新
GPU 1: [batch_1] → 前向 → 反向 → 梯度 all-reduce → 更新
GPU 2: [batch_2] → 前向 → 反向 → 梯度 all-reduce → 更新
GPU 3: [batch_3] → 前向 → 反向 → 梯度 all-reduce → 更新
                             ↓  all-reduce
                    所有 GPU 获得相同梯度
```

**通信开销**：每步一次 all-reduce，通信量 = 模型参数量 × 梯度字节数。

**优点**：实现简单，适用于各种模型架构。**缺点**：每张 GPU 都需要完整模型副本，受限于单卡显存。

### 8.2.2 Gradient Accumulation

当 batch size 受显存限制时，可以将一个逻辑 batch 拆分为多个 micro-batch：

```python
for micro_batch in micro_batches:
    loss = model(micro_batch)
    loss /= grad_acc_steps  # 缩放损失
    loss.backward()         # 累积梯度
optimizer.step()            # 累积完成后统一更新
```

Gradient Accumulation 是 DDP 的常见配套，可以在不增加显存需求的情况下达到大 batch size 的训练效果。

---

## 8.3 ZeRO 系列

ZeRO（Zero Redundancy Optimizer，Rajbhandari et al., 2020）是 DeepSpeed 的核心贡献，通过消除分布式训练中的内存冗余来突破单卡显存瓶颈。

### 8.3.1 训练状态的内存组成

训练过程中，每张 GPU 需要存储三类状态：

| 状态 | 占用 | 说明 |
|------|------|------|
| **模型参数** | $2\Psi$ bytes（FP16） | BF16 下每个参数 2 字节 |
| **梯度** | $2\Psi$ bytes（FP16） | 与参数同尺寸 |
| **优化器状态**（Adam） | $12\Psi$ bytes | momentum + variance + 参数副本（混合精度） |
| **总计** | $16\Psi$ bytes | 以 7B 模型计约 112 GB |

其中优化器状态占比最大（75%），是 ZeRO 优化的首要目标。

### 8.3.2 ZeRO 三阶段

**ZeRO-1**：切分优化器状态
- 每张 GPU 只持有 $1/N$ 的优化器状态
- 需要通信获取完整梯度才能更新自己的分片
- 内存节省：~4×

**ZeRO-2**：切分优化器 + 梯度
- 每张 GPU 持有 $1/N$ 的梯度和优化器状态
- 反向传播后通过 **reduce-scatter** 将梯度分散到各 GPU
- 内存节省：~8×

**ZeRO-3**：切分优化器 + 梯度 + 模型参数
- 每张 GPU 持有 $1/N$ 的全部训练状态
- 前向/反向时通过 **all-gather** 收集当前需要的参数分片
- 计算完毕后丢弃其他 GPU 的参数分片
- 内存节省：~$N$ 倍（$N$ = GPU 数量）

| 阶段 | 通信量 | 内存/GPU | 适用场景 |
|:----:|:------:|:--------:|---------|
| ZeRO-1 | 1×（同 DDP） | $4\Psi + 12\Psi/N$ | 小规模模型优化器状态释放 |
| ZeRO-2 | 1× | $2\Psi + 12\Psi/N$ | 常用，显存压力中等 |
| ZeRO-3 | 1.5×（额外 all-gather） | $16\Psi/N$ | 大模型单卡放不下时 |
| ZeRO-Offload | 增加 CPU 通信 | CPU 显存分担 | 显存极度受限 |

### 8.3.3 ZeRO-Offload 与 ZeRO-Infinity

**ZeRO-Offload**：将优化器状态和梯度卸载到 CPU 内存，GPU 只保留模型参数。代价是 CPU ↔ GPU 通信增加了延迟。

**ZeRO-Infinity**：进一步支持将参数卸载到 CPU 或 NVMe 磁盘。理论上单 GPU 可以训练无限大的模型（受 CPU RAM 限制）。

（参考：Rajbhandari et al., 2020, "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models" [1910.02054]）

---

## 8.4 张量并行（Tensor Parallelism, TP）

### 8.4.1 基本原理

TP 将单个 Transformer 层内的计算拆分到多个 GPU 上执行，适用于**节点内**（因为需要高带宽通信，如 NVLink）。

**Column-wise 切分**（Attention 的 QKV 投影）：

$$[Q_1, Q_2, ..., Q_n] = X \cdot [W_{Q1}, W_{Q2}, ..., W_{Qn}]$$

每张 GPU 持有 $W_{Qi}$ 的一个切片，计算对应的 $Q_i$ 切片。

**Row-wise 切分**（Attention 的 Output 投影）：

$$O = \text{Concat}(O_1, O_2, ..., O_n) \cdot W_O$$

各 GPU 计算 $O_i$ 后通过 **all-reduce** 合并。

### 8.4.2 TP 的通信模式

```
前向：    前一个 all-reduce → 本地计算 → 下一个 all-reduce
          （每层 2 次 all-reduce）

反向：    与正向对称，每层 2 次 all-reduce
```

每个 Transformer 层的 TP 通信量：$4 \times (\text{hidden size} \times \text{seq len}) \times 2 \text{ bytes}$

### 8.4.3 TP 的适用条件

- **必须节点内**（NVLink/NVSwitch 高带宽，通常 600-900 GB/s）
- **TP Size 通常为 2 或 4**（过大则通信开销超过计算收益）
- 训练和推理都适用（vLLM 等推理框架也支持 TP）

（参考：Shoeybi et al., 2019, "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism" [1909.08053]）

---

## 8.5 流水线并行（Pipeline Parallelism, PP）

### 8.5.1 基本原理

PP 将模型的层按连续块分配到不同 GPU 上：

```
GPU 0: Layers  0-7   →  前向 0-7  →  反向 7-0
GPU 1: Layers  8-15  →  前向 8-15 →  反向 15-8
GPU 2: Layers 16-23  →  前向 16-23 →  反向 23-16
GPU 3: Layers 24-31  →  前向 24-31 →  反向 31-24
```

### 8.5.2 PP 气泡问题

简单 PP 的问题是**流水线气泡**（pipeline bubble）——前向传播时，GPU $k$ 必须等待 GPU $k-1$ 的输出，导致 GPU 闲置。

**GPipe 方案**（Huang et al., 2019）：将 mini-batch 拆分为 $M$ 个 micro-batch，流水线填充后反向传播。气泡时间公式：

$$\\text{Bubble Time} = \\frac{P-1}{P-1+M} \\cdot T_{\\text{total}}$$

其中 $P$ 是 PP 度数，$M$ 是 micro-batch 数。当 $M \\gg P$ 时气泡趋近于零，但 micro-batch 不能无限小（GPU 利用率会下降）。实践中 $M$ 取 4-16。

### 8.5.3 1F1B 调度

Megatron-LM 使用的 **1F1B（One-Forward-One-Backward）** 调度在 GPipe 基础上进一步减少气泡：

```
GPipe:     F F F F F → B B B B B         （前向全部完成 后才反向）
                                ↑ 气泡
1F1B:      F F F F → B F B F B F B B     （交错进行）
           warmup →   steady state  → cooldown
```

1F1B 的三个阶段：
1. **Warmup**：连续前向 $P-1$ 个 micro-batch，填充流水线
2. **Steady State**：每完成一个前向立即开始一个反向，交替进行
3. **Cooldown**：流水线清空，只做剩余的反向传播

气泡率从 GPipe 的约 50%（$M=P-1$ 时）降至约 15%。

### 8.5.4 Interleaved 1F1B 🔥

**Interleaved 1F1B**（Narayanan et al., 2021）进一步为每个 GPU 分配**多个不连续的层块**（chunk），轮转执行：

```
标准 PP： GPU 0 = [L0..L7]   GPU 1 = [L8..L15]
Interleaved：GPU 0 = [L0..L3, L16..L19]  GPU 1 = [L4..L7, L20..L23]
```

核心思想：通过让每个 GPU 管理多个层块，可以在第一个块等待下游时切换到第二个块——用空间换时间，进一步填充气泡。气泡率可降至约 5%。代价是通信次数翻倍。

**三种调度方式对比**：

| 调度 | 气泡率 | 额外通信 | 实现复杂度 | 使用者 |
|------|:------:|:------:|:--------:|--------|
| GPipe | ~50%（$M$ ≈ $P$ 时） | 低 | 简单 | 早期方案 |
| 1F1B | ~15% | 低 | 中等 | **Megatron-LM** |
| Interleaved 1F1B | ~5% | 中（更多 P2P） | 较高 | Megatron-LM (可选) |

**工程选择**：>100B 模型预训练时，Interleaved 1F1B 的 5% 气泡率对应"每天多训练 ~1.2 小时的有效算力"——在大规模训练中这笔投入值得。中小模型或微调场景使用 1F1B 即可。

### 8.5.4 PP 的优缺点

| 优点 | 缺点 |
|------|------|
| 跨节点通信量极低（每层边界一次 P2P） | 存在固有气泡（虽可降低但无法消除） |
| 显存节省显著（每 GPU 只存 1/P 的层） | 负载均衡困难（各层计算量不同） |
| 实现相对简单 | 难以动态调整（需在训练前确定分配） |

---

## 8.6 序列并行（Sequence Parallelism, SP）

### 8.6.1 为什么需要 SP

标准 TP 只切分权重矩阵，但 **Dropout 和 LayerNorm 是在序列维度上操作的**——如果序列长度很长（128K+），这些操作本身也可能显存溢出。

SP 将序列维度切分到多 GPU，每张 GPU 只处理序列的一部分：

```
Token 0-8191 → GPU 0
Token 8192-16383 → GPU 1
Token 16384-24575 → GPU 2
...
```

### 8.6.2 Ring Attention

Ring Attention（Liu et al., 2023）是 SP 在 Attention 计算中的一种高效实现。它将序列的 QKV 切分到多 GPU，通过环形通信在每张 GPU 上逐步计算完整的 Attention 输出。

Ring Attention 使**超长序列训练**（1M+ tokens）成为可能，代价是增加了通信延迟。

（参考：Liu et al., 2023, "Ring Attention with Blockwise Transformers for Near-Infinite Context"）

---

## 8.7 FSDP（Fully Sharded Data Parallel）

### 8.7.1 FSDP 的原理

FSDP 是 PyTorch 原生的分布式训练方案，设计理念与 ZeRO-3 类似但完全集成在 PyTorch 生态中。

```
完整模型 → 分片到 N 个 GPU
前向：  all-gather 收集参数 → 计算 → 丢弃其他 GPU 的参数
反向：  all-gather 收集参数 → 计算梯度 → reduce-scatter 分发梯度
更新：  每张 GPU 用自己的优化器状态分片更新参数分片
```

### 8.7.2 FSDP 的 Sharding Strategy

| 策略 | 通信量 | 显存节省 | 适用场景 |
|:----:|:------:|:--------:|---------|
| **NO_SHARD** | 1×（同 DDP） | 0 | 等同于 DDP |
| **SHARD_GRAD_OP** | 1× | 约 50%（切分梯度+优化器） | 类似 ZeRO-2 |
| **FULL_SHARD** | 1.5× | 约 $N$ 倍（全切分） | 类似 **ZeRO-3** （推荐） |
| **HYBRID_SHARD** | 混合 | 节点内 FULL + 跨节点 NO | 跨节点通信优化 |

### 8.7.3 FSDP 与 ZeRO-3 的对比

| 维度 | ZeRO-3 | FSDP |
|------|--------|------|
| 生态系统 | DeepSpeed | **PyTorch 原生** |
| API 易用性 | 需额外 config 文件 | `wrap` API 更简洁 |
| 通信优化 | 更好的通信计算重叠 | 逐渐追赶 |
| MoE 支持 | ✅ 原生支持 | ⚠️ 社区支持中 |
| 灵活性 | 更成熟 | 迭代更快 |

**选型建议**：PyTorch 生态优先选 FSDP；需要 DeepSpeed 的 MoE 或 ZeRO-Offload 特有功能时选 ZeRO-3。

---

## 8.8 专家并行（Expert Parallelism, EP）🔥

### 8.8.1 为什么需要 EP

在 MoE 模型中，标准的数据并行使每个 GPU 拥有完整的 MoE 层——所有专家都在每张卡上存一份。这对于参数量巨大的 MoE 模型不可行（DeepSeek-V3 有 256 个专家 × 细粒度参数 = 数千亿参数）。

**专家并行**将不同专家放置在不同 GPU 上，通过 **all-to-all** 通信将 token 路由到对应的专家。

### 8.8.2 EP 的基本流程

```mermaid
flowchart TD
    A["Token → Router 决定分配给专家 E_a, E_b, ..."]
    A --> B["Token Dispatch (Scatter)<br/>将 token 发送到专家所在的 GPU"]
    B -->|all-to-all 通信| C["Expert Compute<br/>每张 GPU 在自己的专家上处理收到的 token"]
    C --> D["Token Combine (Gather)<br/>将处理后的 token 送回原始 GPU"]
    D -->|all-to-all 通信| E["后续层处理"]
```

**通信模式**：每层 MoE 需要 2 次 all-to-all（dispatch + combine），这是 EP 的主要性能瓶颈。

### 8.8.3 EP vs TP vs DP

对于 MoE 模型，三种并行策略的职责不同：

| 策略 | 切分对象 | MoE 中的角色 |
|------|---------|-------------|
| **DP** | 数据（batch） | 处理不同的训练样本 |
| **TP** | 层内权重 | 切分 Attention 和 Shared Expert 的权重 |
| **EP** | **专家** | 将不同专家分配到不同 GPU |

### 8.8.4 混合并行策略（MegaScale-MoE）

实际大规模训练中，三种策略组合使用（以 64 GPU 集群训练 DeepSeek-V3 规模为例）：

```
64 GPUs：
  DP = 4（4 路数据并行）
  TP = 4（4 路张量并行，节点内）
  EP = 4（4 路专家并行，跨节点）

总 world_size = DP × TP × EP = 4 × 4 × 4 = 64
```

**MegaScale-MoE**（2505.11432）进一步优化了这种组合：
- 自定义 EP 调度策略：将热点专家复制到多个 GPU
- 通信计算重叠：在专家计算的同时发起下一轮 all-to-all
- 细粒度的显存管理：只缓存当前阶段需要的专家参数

（参考："MegaScale-MoE: Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production" [2505.11432]）

---

## 8.9 MoE 分布式训练的特殊挑战 🔥

### 8.9.1 路由不均导致的计算倾斜

MoE 的核心问题之一：**某些专家可能比其他人分配到更多 token**。

- 即使有负载均衡 loss，短期内仍可能出现不均
- 部分专家过载 → 该 GPU 计算时间变长 → 成为 all-to-all 的 straggler
- 整个训练管线的速度受限于最慢的 GPU

**缓解方案**：
- Expert Bag（将多个小专家打包到同一 GPU，减少计算不均匀性）
- 动态负载均衡（运行中监测路由分布，动态迁移热点专家）
- MegaScale-MoE 的冗余专家复制（将热点专家额外复制一份）

### 8.9.2 显存规划

MoE 模型的显存分布与密集模型有本质区别：

| 组件 | 密集模型 | MoE 模型 |
|------|---------|----------|
| Attention + Embedding | 全部参数 | 全部参数（每 GPU 一份） |
| Shared Expert | 不适用 | 全部参数（每 GPU 一份） |
| Routed Experts | 不适用 | **仅 1/EP 的参数**（按专家并行分布） |
| 激活参数 | = 总参数 | 远小于总参数 |
| 总参数 | 全部显存 | **远大于每 GPU 显存** |

**对显存规划的影响**：
- 需要为总参数预留足够的跨 GPU 聚合显存
- 专家参数按 EP 分布，不复制
- 激活参数小，但中间激活（activation memory）仍然与序列长度成正比

### 8.9.3 通信瓶颈

EP 的 all-to-all 通信模式对网络带宽要求极高：

| 通信类型 | 密集模型 | MoE 模型 |
|---------|---------|---------|
| **节点内** | NVLink all-reduce（DP 梯度同步） | NVLink all-reduce + all-to-all |
| **跨节点** | RDMA all-reduce（ZeRO-3 参数收集） | **RDMA all-to-all**（EP dispatch/combine） |

all-to-all 的挑战：
- 不同于 all-reduce（固定通信量），all-to-all 的通信量随 batch size 线性增长
- 跨节点 all-to-all 需要 RDMA 网络（InfiniBand 或 RoCE）
- 通信模式是"多对多"，需要全网状带宽

**NVIDIA 优化方案**：在节点内使用 NVLink 做 TP，跨节点使用 IB 做 EP 的 all-to-all，将不同通信类型解耦到不同网络上。

（参考：NVIDIA, "Optimizing Communication for Mixture-of-Experts Training with Hybrid Expert Parallel"）

---

## 8.10 通信拓扑与网络

### 8.10.1 节点内通信

| 技术 | 带宽 | 延迟 |
|------|------|------|
| **NVLink 2.0** (V100) | 300 GB/s | ~1 µs |
| **NVLink 3.0** (A100) | 600 GB/s | ~1 µs |
| **NVLink 4.0** (H100) | 900 GB/s | ~1 µs |
| **PCIe 4.0 x16** | 32 GB/s | ~10 µs |
| **PCIe 5.0 x16** | 64 GB/s | ~5 µs |

NVLink 通信通常用于 TP（最频繁的通信）和节点内 all-reduce。

### 8.10.2 跨节点通信

| 技术 | 带宽 | 典型拓扑 |
|------|------|---------|
| **InfiniBand (NDR)** | 400-800 Gb/s | Fat Tree / Dragonfly |
| **RoCE v2** | 100-400 Gb/s | Fat Tree |
| **Ethernet** | 10-100 Gb/s | Spine-Leaf |

跨节点通信是系统扩展的主要瓶颈。常见的优化策略：

1. **通信计算重叠（Overlap）**：在下一层的计算中发起当前层的通信
2. **梯度压缩**：对梯度进行量化或稀疏化后再传输
3. **分层通信**：节点内用 NVLink（高带宽短距离），跨节点用 IB（长距离）

---

## 8.11 混合精度训练

### 8.11.1 FP16 / BF16 / FP8

| 精度 | 指数位 | 尾数位 | 表示范围 | 适用 |
|:----:|:------:|:------:|---------|------|
| **FP32** | 8 | 23 | 最广 | 权重更新和累积 |
| **BF16** | 8 | 7 | 同 FP32 | ⭐ 训练首选（无溢出风险） |
| **FP16** | 5 | 10 | 窄 | 训练需 Loss Scaling |
| **FP8** (E4/E5) | 4-5 | 3 | 最窄 | 推理加速，训练尚在探索 |

### 8.11.2 Loss Scaling

FP16 训练时，由于小梯度的数值小于 FP16 的最小可表示值，需要动态缩放：

```python
scaler = torch.cuda.amp.GradScaler()
with torch.cuda.amp.autocast():
    loss = model(batch)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

BF16 因与 FP32 表示范围相同，基本不需要 Loss Scaling，是当前训练的首选精度。

---

## 8.12 典型配置实战

### 按模型规模推荐并行策略

| 模型规模 | 显存需求 | 推荐策略 | 所需 GPU |
|---------|---------|---------|---------|
| **7B** | ~56 GB (BF16) | DDP / FSDP | 1-8 张 A100 80G |
| **13B** | ~104 GB | FSDP (FULL_SHARD) 或 ZeRO-3 | 2-8 张 A100 |
| **70B** | ~560 GB | FSDP + TP=2 或 ZeRO-3 + TP=2 | 8-32 张 A100 |
| **400B (Dense)** | ~3.2 TB | TP=4 + PP=4 + ZeRO-3 | 128-256 GPU |
| **1T (MoE)** | 总参数量大 / 激活参数少 | **TP=4 + PP=4 + EP=8** | 256+ GPU |

### 典型训练脚本配置

```bash
# 70B 模型：FSDP FULL_SHARD + TP=2
torchrun --nproc_per_node=16 train.py \
  --model 70B \
  --fsdp full_shard \
  --tp 2 \
  --batch_size 2M_tokens \
  --lr 1.5e-4 \
  --bf16

# MoE 模型：ZeRO-3 + TP=4 + EP=8 (256 GPUs)
deepspeed train.py \
  --model moe-1T \
  --zero_stage 3 \
  --tp 4 \
  --ep 8 \
  --train_batch_size 4M \
  --moe_load_balance aux_loss_free
```

---

## 参考来源

- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — Rajbhandari et al., SC 2020. [Used for: §8.3]
- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) — Shoeybi et al., NeurIPS 2019. [Used for: §8.4, §8.5]
- [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) — Narayanan et al., SC 2021. [Used for: §8.5.3]
- [MegaScale-MoE: Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production](https://arxiv.org/abs/2505.11432) — 2025. [Used for: §8.8.4, §8.9]
- [Optimizing Communication for Mixture-of-Experts Training with Hybrid Expert Parallel](https://developer.nvidia.com/blog/optimizing-communication-for-mixture-of-experts-training-with-hybrid-expert-parallel/) — NVIDIA. [Used for: §8.9.3]
- [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01801) — Liu et al., 2023. [Used for: §8.6.2]
- [PyTorch FSDP Documentation](https://pytorch.org/docs/stable/fsdp.html) — PyTorch. [Used for: §8.7]
- [DeepSpeed Documentation](https://www.deepspeed.ai/) — Microsoft. [Used for: §8.3]
- [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) — DeepSeek-AI, 2024. [Used for: §8.9.1]
