# 12 常用框架指南

> 大模型训练、微调、推理、对齐的主流框架选型与核心原理。

---

## 12.1 框架全景总览

| 框架 | 定位 | 核心场景 | 维护方 | 活跃度 |
|------|------|---------|--------|--------|
| **HuggingFace Transformers** | 全栈实验框架 | 模型加载、训练、推理、评测 | Hugging Face | ⭐⭐⭐⭐⭐ |
| **Megatron-LM** | 大规模分布式训练 | 千亿级参数预训练 | NVIDIA | ⭐⭐⭐⭐ |
| **DeepSpeed** | 分布式训练优化引擎 | ZeRO、混合精度、MoE 支持 | Microsoft | ⭐⭐⭐⭐⭐ |
| **OpenRLHF** | RLHF/GRPO 对齐训练 | PPO、DPO、GRPO 全流程 | OpenRLHF 社区 | ⭐⭐⭐⭐ |
| **vLLM** | 高性能推理引擎 | LLM Serving、PagedAttention | UC Berkeley | ⭐⭐⭐⭐⭐ |
| **LLaMA-Factory** | 高效微调框架 | LoRA/QLoRA/全参微调 | 北京航空航天大学 | ⭐⭐⭐⭐ |
| **MS-Swift** | ModelScope 微调框架 | 全链路微调 + Agent 训练 | Alibaba (ModelScope) | ⭐⭐⭐ |

---

## 12.2 HuggingFace Transformers ⭐

### 12.2.1 定位

HuggingFace Transformers 是目前最广泛使用的 LLM 实验框架，提供统一的 API 接口来加载、训练和推理数百种预训练模型。它是通往所有其他框架的"入口"——大多数框架都提供 Transformers 兼容接口。

### 12.2.2 核心组件

```
Transformers
  ├── Model（AutoModel / AutoModelForCausalLM 等）
  ├── Tokenizer（AutoTokenizer）
  ├── Trainer（训练循环封装）
  ├── Pipeline（推理流水线）
  └── Configuration（AutoConfig）

Accelerate（底层加速引擎）
  ├── 自动混合精度 (AMP)
  ├── 多 GPU/TPU 数据并行
  ├── FSDP 集成
  └── DeepSpeed 集成

Datasets（数据加载）
  ├── 流式加载（大模型友好）
  ├── 预置数据集 5000+
  └── 数据映射/过滤/shuffle

Evaluate（评估）
  ├── 标准指标（perplexity, BLEU, ROUGE）
  └── 自定义评估回调
```

### 12.2.3 Trainer vs Accelerate

**Trainer** 是高级 API，封装了训练循环、日志、评估、断点续训等：

```python
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B")
args = TrainingArguments(
    output_dir="./output",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    fp16=True,
    logging_steps=10,
    save_steps=500,
)
trainer = Trainer(model=model, args=args, train_dataset=dataset)
trainer.train()
```

**Accelerate** 是底层引擎，Trainer 底层也依赖它。当需要自定义训练逻辑时，直接使用 Accelerate：

```python
from accelerate import Accelerator
accelerator = Accelerator()
model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
for batch in dataloader:
    outputs = model(**batch)
    loss = outputs.loss
    accelerator.backward(loss)
    optimizer.step()
```

### 12.2.4 集成 DeepSpeed 和 FSDP

Transformers Trainer 可以直接加载 DeepSpeed 配置：

```bash
deepspeed --num_gpus=8 train.py --deepspeed ds_config.json
```

FSDP（Fully Sharded Data Parallel）是 PyTorch 原生的分布式方案，通过 Accelerate 集成：

```python
# 通过 accelerate config 或直接参数指定
TrainingArguments(
    fsdp="full_shard",
    fsdp_config={"fsdp_offload_params": True}
)
```

### 12.2.5 适用场景

- ✅ 快速原型验证和实验
- ✅ 中小规模微调和训练
- ✅ 模型加载、评测和部署前的验证
- ✅ 作为其他框架的"前置层"

- ❌ 大规模预训练（推荐 Megatron + DeepSpeed）
- ❌ RLHF 全流程（推荐 OpenRLHF）
- ❌ 高性能推理服务（推荐 vLLM）

---

## 12.3 Megatron-LM ⭐

### 12.3.1 定位

Megatron-LM 是 NVIDIA 推出的分布式训练框架，专注于**超大规模预训练**场景。它提供了标准 Transformers 不具备的多种模型并行策略。

### 12.3.2 三种并行策略

**① Tensor Parallelism（张量并行）**

将一个 Transformer 层内的计算拆分到多个 GPU 上执行：

```
标准：一个 GPU 完成整层计算
TP： Q/K/V 投影矩阵按列切分，每块 GPU 只计算一部分
    然后通过 all-reduce 合并结果
```

- 适合单节点内（NVLink 高带宽）
- 可减少每 GPU 显存占用，但增加通信开销
- 典型的 TP size 为 2 或 4（8 GPU 节点内）

**② Pipeline Parallelism（流水线并行）**

将模型的层分配到不同 GPU 上，每个 GPU 负责连续的一段层：

```
GPU 0: Layers 0-7
GPU 1: Layers 8-15
GPU 2: Layers 16-23
GPU 3: Layers 24-31
```

Megatron 使用 **1F1B（One-Forward-One-Backward）调度** 来减少流水线气泡（pipeline bubble），将闲置时间从约 50% 降到约 15%。

**③ Data Parallelism（数据并行）**

每个 GPU 持有完整模型副本，数据切分到各 GPU 上并行处理。这是最简单的并行方式，但显存天花板限制模型大小。

### 12.3.3 组合策略

实际大规模训练中，三种策略叠加使用：

```python
# Megatron 配置示例
model = GPTModel(
    tensor_model_parallel_size=4,   # 张量并行度 4
    pipeline_model_parallel_size=8, # 流水线并行度 8
    # 数据并行度由 world_size / (4*8) 自动确定
)
```

这种组合的典型使用方式（以 8 节点 × 8 GPU = 64 GPU 为例）：
- TP=4：每个节点内 4 张卡做张量并行
- PP=4：按节点分组做流水线并行（2 节点一组）
- DP=4：4 组数据并行

### 12.3.4 Megatron 与 Transformers 的对比

| 维度 | Transformers | Megatron |
|------|-------------|----------|
| 目标 | 通用实验框架 | 超大规模预训练 |
| 模型并行 | 仅 FSDP | TP + PP + DP 三合一 |
| 代码侵入 | 低，AutoModel 开箱即用 | 高，需使用 Megatron 自建 Model |
| 灵活度 | 高 | 低（针对特定架构优化） |
| 适用规模 | ≤ 13B 参数 | ≥ 13B 参数 |

### 12.3.5 适用场景

- ✅ 百亿/千亿参数模型的预训练
- ✅ 需要 TP + PP 多种并行策略组合的训练
- ✅ NVIDIA GPU 集群上的大规模训练

- ❌ 快速实验和原型验证
- ❌ 单卡或小规模训练
- ❌ 微调任务

（参考：Shoeybi et al., 2019, "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism" [1909.08053]）

---

## 12.4 DeepSpeed ⭐

### 12.4.1 定位

DeepSpeed 是 Microsoft 推出的分布式训练优化引擎，其核心价值在于**用更少的硬件训练更大的模型**。它与 Transformers 和 Megatron 互补，是 LLM 训练的基础设施层。

### 12.4.2 ZeRO 系列（核心创新）

ZeRO（Zero Redundancy Optimizer）系列是 DeepSpeed 的最重要贡献，通过消除优化器状态、梯度和参数的内存冗余来支持超大规模训练。

| 阶段 | 分工 | 内存节省 | 通信开销 |
|------|------|---------|---------|
| **ZeRO-1** | 切分优化器状态（Adam momentum + variance） | ~4× | 低 |
| **ZeRO-2** | 切分优化器 + 梯度 | ~8× | 中 |
| **ZeRO-3** | 切分优化器 + 梯度 + 模型参数 | ~DP 的 N 倍（N=GPU 数） | 高 |

**工作原理**：

```
ZeRO-3 示例（16 GPU 训练 13B 模型）:
  每个 GPU 持有：1/16 的优化器状态 + 1/16 的梯度 + 1/16 的模型参数
  计算时：通过 all-gather 收集需要的参数
  更新时：reduce-scatter 分发梯度
```

### 12.4.3 ZeRO Offload

ZeRO-3 支持将优化器状态和参数卸载到 CPU/NVMe 内存：

- **ZeRO-Offload**：优化器状态 → CPU RAM（+ 梯度计算在 CPU 上执行）
- **ZeRO-Infinity**：所有状态可按需卸载到 CPU 或 NVMe

这让**单 GPU 也能训练大模型**——例如单张 RTX 3090（24GB）通过 ZeRO-Offload 可训练 13B 模型（虽慢但可行）。

### 12.4.4 DeepSpeed MoE

DeepSpeed 提供了内置的 MoE 支持，与 Megatron 配合使用：

- **DeepSpeed-MoE**：支持细粒度专家 + 共享专家隔离
- Token 路由的负载均衡（auxiliary loss）
- 与 ZeRO 配合：MoE 参数可以利用 ZeRO-3 进一步分散

### 12.4.5 DeepSpeed 配置示例

```json
{
  "train_batch_size": 64,
  "gradient_accumulation_steps": 8,
  "fp16": {"enabled": true},
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    },
    "offload_param": {
      "device": "cpu"
    }
  }
}
```

### 12.4.6 适用场景

- ✅ Transformers + DeepSpeed 是中小团队大规模训练的标准组合
- ✅ 显存受限的硬件上训练大模型（ZeRO-Offload）
- ✅ 与 Megatron 组合进行超大规模训练
- ✅ MoE 模型的训练支持

- ❌ 推理场景（推荐使用专门的推理框架）

（参考：Rajbhandari et al., 2020, "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models" [1910.02054]）

---

## 12.5 OpenRLHF ⭐

### 12.5.1 定位

OpenRLHF 是一个专注于 RLHF/RL 对齐训练的开源框架。它整合了 PPO、DPO、GRPO 等多种对齐算法，并提供完整的训练管线。

### 12.5.2 核心组件

```
OpenRLHF
  ├── Models（Actor/Reference/Reward/Critic 模型管理）
  ├── Trainers（PPOTrainer, DPOTrainer, GRPOTrainer）
  ├── Datasets（偏好数据集、提示数据集）
  ├── Rewards（Reward Model 训练与集成）
  └── Ray（分布式调度，支持大规模扩展）
```

### 12.5.3 支持的算法

| 算法 | 是否需要 RM | 是否需要 Value Model | 典型场景 |
|------|------------|---------------------|---------|
| **PPO** | ✅ 是 | ✅ 是 | 完整 RLHF 管线 |
| **DPO** | ❌ 否（隐式偏好） | ❌ 否 | 静态偏好数据微调 |
| **GRPO** | ❌ 否（可验证奖励） | ❌ 否（组内归一化） | 推理类任务（DeepSeek-R1 风格） |

### 12.5.4 与 DeepSpeed 的集成

OpenRLHF 通常与 DeepSpeed 配合使用来处理大模型的显存压力：

- Actor 和 Reference 模型使用 ZeRO-2/3 并行
- Reward 和 Critic 模型共享同一个模型实例以减少显存
- 使用混合精度训练（bf16/fp16）

### 12.5.5 适用场景

- ✅ RLHF 全流程训练（PPO 管线）
- ✅ 基于 GRPO 的推理能力训练
- ✅ 偏好对齐实验（DPO 快速验证）
- ✅ 需要分布式扩展的对齐训练

- ❌ 基础 SFT 训练（推荐 LLaMA-Factory 或 Transformers）
- ❌ 推理部署

（参考：OpenRLHF GitHub [github.com/OpenRLHF/OpenRLHF]）

---

## 12.6 vLLM ⭐

### 12.6.1 定位

vLLM 是当前最广泛使用的 LLM 推理引擎，核心创新是 **PagedAttention**——一种高效管理 KV Cache 的内存管理机制。

### 12.6.2 PagedAttention

标准 Attention 的 KV Cache 采用**连续内存分配**，导致：
- 内存碎片（内部和外部）
- 预留最大序列长度导致浪费
- 无法高效共享相同前缀的请求

**PagedAttention** 借鉴操作系统的虚拟内存分页思想：

```
标准 KV Cache: [连续的 KV 块 | 预留大量空闲空间]
PagedAttention:  [KV 块 0] [KV 块 1] ... [KV 块 N]
                 （非连续存储，通过页表映射）
```

| 特性 | 标准实现 | PagedAttention |
|------|---------|----------------|
| 内存分配 | 连续，预分配 | 按需分页，非连续 |
| 内存浪费 | 高（预分配 + 碎片） | 低（接近 0 浪费） |
| 前缀共享 | 不支持 | ✅ Copy-on-Write 共享 |
| 典型吞吐提升 | — | **2-4×** |

### 12.6.3 关键功能

| 功能 | 说明 |
|------|------|
| **Continuous Batching** | 动态批处理：不同请求可以随时加入/离开当前批次 |
| **Prefix Caching** | 自动缓存和共享相同 prompt 前缀的 KV Cache |
| **Speculative Decoding** | 投机解码支持（使用小模型草稿加速） |
| **Chunked Prefill** | 将长 prompt 的 prefill 阶段分割，避免阻塞 decode |
| **Automatic Prefix Caching (APC)** | 自动检测并复用 KV Cache 前缀 |
| **FP8 / INT4 / INT8 量化** | 支持多种量化格式的推理 |
| **Multi-LoRA** | 同时加载多个 LoRA 适配器，按请求动态切换 |

### 12.6.4 使用方式

```python
# 离线批处理
from vllm import LLM, SamplingParams
llm = LLM(model="meta-llama/Llama-3.1-8B-Instruct")
outputs = llm.generate(["Hello!", "What is AI?"])

# OpenAI 兼容 API 服务
# vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8000
# curl http://localhost:8000/v1/chat/completions ...
```

### 12.6.5 适用场景

- ✅ 生产环境的高吞吐 LLM 推理服务
- ✅ 需要长上下文支持的场景（PagedAttention 天然优势）
- ✅ 同时服务多个模型或多 LoRA 适配器
- ✅ 需要 OpenAI 兼容 API 的部署

- ❌ 模型训练
- ❌ 非推理类任务

（参考：Kwon et al., 2023, "Efficient Memory Management for Large Language Model Serving with PagedAttention" [2309.06180]）

---

## 12.7 LLaMA-Factory

### 12.7.1 定位

LLaMA-Factory（后更名为 LLaMA-Factory）是一个统一的高效微调框架，支持 100+ 种模型和多种微调方法。它以 **"一套代码微调所有模型"** 为设计目标。

### 12.7.2 支持的微调方法

| 方法 | 参数量更新 | 显存节省 | 推荐场景 |
|------|-----------|---------|---------|
| **Full** | 全部参数 | 基准 | 有足够算力时 |
| **LoRA** | 0.1-1% | 3-5× | 通用微调，最常用 |
| **QLoRA** | 0.1-1%（4-bit base） | 8-10× | 单卡微调大模型 |
| **DoRA** | 同 LoRA | 同 LoRA | 需要权重解耦时 |
| **GaLORe** | 少量（梯度低秩） | 4-6× | 新方法，效果待验证 |
| **Adapter** | 少量 | 3-4× | 早期方法，已较少使用 |
| **Prefix Tuning** | 少量 | 2-3× | 输入侧适配 |

### 12.7.3 训练覆盖范围

LLaMA-Factory 的覆盖范围很广：
- **SFT**（监督微调）— 指令数据微调
- **DPO / CPO / ORPO / SimPO** — 偏好对齐（多种方法）
- **PT**（Pre-Training）— 继续预训练
- **Reward Modeling** — 奖励模型训练
- **PPO** — RLHF 第三阶段

### 12.7.4 适用场景

- ✅ 中小团队的日常微调需求（覆盖最全）
- ✅ 资源受限时的 QLoRA 微调
- ✅ 快速对比不同微调方法的效果
- ✅ 从 SFT 到 DPO 的完整微调管线

- ❌ 超大规模预训练（推荐 Megatron + DeepSpeed）
- ❌ RLHF 大规模训练（推荐 OpenRLHF）

（参考：LLaMA-Factory GitHub [github.com/hiyouga/LLaMA-Factory]）

---

## 12.8 MS-Swift

### 12.8.1 定位

MS-Swift（Scalable lightWeight Infrastructure for Fine-Tuning）是阿里云 ModelScope 社区推出的微调框架，与 LLaMA-Factory 定位相似但更强调**与 ModelScope 生态的集成**和**多模态支持**。

### 12.8.2 核心特性

| 特性 | 说明 |
|------|------|
| **模型广度** | 支持 400+ 模型（含 LLaMA、Qwen、DeepSeek、ChatGLM 等） |
| **多模态** | 原生支持 LLaVA、Qwen-VL、InternVL 等多模态模型微调 |
| **Agent 训练** | 支持 Agent 类型的训练数据格式和评估 |
| **训练方法** | LoRA、QLoRA、Full、Adapter 等多种方法 |
| **ModelScope 集成** | 与魔搭社区的模型库、数据集、评测流水线深度集成 |
| **Deploy** | 内置 vLLM 和 TGIs 的部署适配 |

### 12.8.3 与 LLaMA-Factory 对比

| 维度 | LLaMA-Factory | MS-Swift |
|------|---------------|----------|
| 模型支持 | 100+（主流模型） | 400+（含更多国产模型） |
| 多模态 | 有限支持 | **优先支持** |
| 社区生态 | HuggingFace | **ModelScope** |
| Agent 训练 | 有限（需自定义） | **原生支持** |
| 更新频率 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| 中文支持 | 好（社区活跃） | **最佳**（阿里云维护） |

### 12.8.4 适用场景

- ✅ 需要微调国产模型（Qwen、ChatGLM、Yi 等）
- ✅ 多模态模型微调
- ✅ Agent 类型训练数据的处理和微调
- ✅ 使用 ModelScope 生态的用户

- ❌ 纯 HuggingFace 生态用户（推荐 LLaMA-Factory）
- ❌ 大规模 RLHF 训练

（参考：MS-Swift GitHub [github.com/modelscope/ms-swift]）

---

## 12.9 框架选型决策指南

### 场景 → 框架映射

```
你有 8 张 A100，想微调 7B 模型
  → LLaMA-Factory（LoRA/QLoRA）或 Transformers（全参）
  → 数据用 Datasets 加载

你要从头预训练 70B 模型
  → Megatron-LM + DeepSpeed（ZeRO-3 + TP + PP）
  → 配置复杂但必须

你要做 RLHF 对齐
  → OpenRLHF（PPO/DPO/GRPO）
  → 与 DeepSpeed 组合处理显存

你要部署推理服务
  → vLLM（PagedAttention + Continuous Batching）
  → 配合 LoRA 适配器管理

你要对齐 + 部署全包
  → LLaMA-Factory（微调）→ vLLM（部署）

你需要多模态微调
  → MS-Swift（原生多模态支持）

你需要 ModelScope 生态
  → MS-Swift
```

### 框架组合模式

```
实验阶段：Transformers + Datasets + Accelerate
微调阶段：LLaMA-Factory 或 MS-Swift
对齐训练：OpenRLHF + DeepSpeed
大规模预训练：Megatron + DeepSpeed
推理部署：vLLM + 量化工具
```

---

## 参考来源

- [HuggingFace Transformers Documentation](https://huggingface.co/docs/transformers/) — Hugging Face. [Used for: §12.2]
- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) — Shoeybi et al., NeurIPS 2019. [Used for: §12.3]
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — Rajbhandari et al., SC 2020. [Used for: §12.4]
- [DeepSpeed Documentation](https://www.deepspeed.ai/) — Microsoft. [Used for: §12.4]
- [OpenRLHF GitHub](https://github.com/OpenRLHF/OpenRLHF) — OpenRLHF Community. [Used for: §12.5]
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — Kwon et al., SOSP 2023. [Used for: §12.6]
- [vLLM Documentation](https://docs.vllm.ai/) — vLLM Team. [Used for: §12.6]
- [LLaMA-Factory GitHub](https://github.com/hiyouga/LLaMA-Factory) — hiyouga et al. [Used for: §12.7]
- [MS-Swift GitHub](https://github.com/modelscope/ms-swift) — ModelScope Community. [Used for: §12.8]
