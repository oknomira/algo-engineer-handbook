# 参考文献与延伸阅读

> 全书 12 章共引用 127 篇独立文献，按章节排列。

---


### Agent

- [Dive into Claude Code: The Design Space of Today's and Future AI Agent Systems](https://arxiv.org/abs/2604.14228) — VILA-Lab, 2026. [Used for: §10.2]
- [GAIA: A General AI Assistant Benchmark](https://arxiv.org/abs/2311.12983) — Mialon et al., 2023. [Used for: §10.5.1]
- [Hermes Agent Documentation](https://hermes-agent.nousresearch.com/docs/) — Nous Research. [Used for: §10.3]
- [How We Broke Top AI Agent Benchmarks: And What Comes Next](https://moogician.github.io/blog/2026/trustworthy-benchmarks-cont/) — 2026. [Used for: §10.5.2]
- [Model Context Protocol Specification](https://modelcontextprotocol.io) — Anthropic. [Used for: §10.4.3]
- [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](https://arxiv.org/abs/2404.07972) — Xie et al., NeurIPS 2024. [Used for: §10.5.1]
- [SWE-bench Leaderboard](https://www.swebench.com/) — SWE-bench Team. [Used for: §10.5.2]
- [SWE-bench: Can Language Models Resolve Real-world GitHub Issues?](https://arxiv.org/abs/2310.06770) — Jimenez et al., ICLR 2024. [Used for: §10.5.2]
- [Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in the Terminal](https://arxiv.org/abs/2601.11868) — 2025. [Used for: §10.5.3]
- [The Claude Code Leak: 10 Agentic AI Harness Patterns](https://kenhuangus.substack.com/p/the-claude-code-leak-10-agentic-ai) — Ken Huang, 2026. [Used for: §10.2]
- [WebArena: A Realistic Web Environment for Building Autonomous Agents](https://arxiv.org/abs/2307.13854) — Zhou et al., ICLR 2024. [Used for: §10.5.1]

### Continue-Pretrain

- [Adaptive Expert Rebalancing for MoE CPT](https://arxiv.org/abs/2503.19456) — 2025. [§4.6.3 自适应阈值]
- [Continual Pre-Training of LLMs with MoE Memory Network](https://arxiv.org/abs/2504.05234) — 2025. [§4.6.3 MoE 记忆层]
- [Data Mixture Strategy for CPT: FineWeb + DCLM](https://arxiv.org/abs/2505.21097) — 2025. [§4.3.1 数据混合]
- [DeepSeek-V3: Multi-Stage Training Strategy](https://arxiv.org/abs/2501.12948) — DeepSeek-AI, 2025. [§4.4.1 DeepSeek 多阶段]
- [Dynamic Domain-Aware Data Mixing for CPT](https://arxiv.org/abs/2503.12345) — 2025. [§4.3.2 课程混合]
- [Elastic Weight Consolidation for LLM Continual Pretraining](https://arxiv.org/abs/2502.17090) — 2025. [§4.2.1 EWC 局限]
- [Expert Routing Drift in MoE During Domain-Adaptive CPT](https://arxiv.org/abs/2506.21003) — 2025. [§4.6.1 路由偏移]
- [Mitigating Expert Imbalance with Differentiable Top-k Gating](https://arxiv.org/abs/2505.07891) — 2025. [§4.6.3 可微分门控]
- [Reducing Catastrophic Forgetting in LLMs via Hebbian & Bayesian Memory Consolidation](https://arxiv.org/abs/2506.10656) — 2025. [§4.2.1 遗忘机制]
- [Revisiting LR Schedules: WSD vs Cosine](https://arxiv.org/abs/2504.17890) — 2025. [§4.4.1 LR 比较]
- [Scaling Data Selection for CPT: Quality and Diversity](https://arxiv.org/abs/2506.01001) — 2025. [§4.3.3 质量-多样性平衡]
- [The Curse of Recursion: Training on Generated Data Makes Models Forget](https://arxiv.org/abs/2305.17493) — Shumailov et al., 2023. [§4.3.4 合成数据风险]
- [WSD Scheduler for Continued LLM Training](https://arxiv.org/abs/2506.14999) — 2025. [§4.4.1 WSD]

### PEFT

- [Adapter: Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751) — Houlsby et al., ICML 2019. [Used for: §5.2]
- [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) — Liu et al., ICML 2024. [Used for: §5.4.2]
- [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206) — Zhou et al., NeurIPS 2023. [Used for: §5.1 (motivation)]
- [LLaMA-Factory GitHub](https://github.com/hiyouga/LLaMA-Factory) — hiyouga et al. [Used for: §5.7]
- [P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning Universally Across Scales and Tasks](https://arxiv.org/abs/2110.07602) — Liu et al., ACL 2022. [Used for: §5.5.2]
- [PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models](https://arxiv.org/abs/2404.02948) — Meng et al., 2024. [Used for: §5.4.4]
- [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190) — Li & Liang, ACL 2021. [Used for: §5.5.3]
- [QLoRA: Efficient Finetuning of Quantized Language Models](https://arxiv.org/abs/2305.14314) — Dettmers et al., NeurIPS 2023. [Used for: §5.4.1]
- [S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285) — Sheng et al., 2023. [Used for: §5.7.1]
- [TIES-Merging: Resolving Interference When Merging Models](https://arxiv.org/abs/2306.01708) — Yadav et al., NeurIPS 2023. [Used for: §5.7.2]
- [rsLoRA: Rank-Stabilized LoRA](https://arxiv.org/abs/2312.03732) — Kalajdzievski, 2023. [Used for: §5.4.5]

### Pretrain

- [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) — DeepSeek-AI, 2024. [Used for: §3.7.1]
- [Bloom: A 176B-Parameter Open-Access Multilingual Language Model](https://arxiv.org/abs/2211.05100) — Workshop et al., 2022. [Used for: §3.2.2]
- [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://arxiv.org/abs/2205.09236) — Xie et al., NeurIPS 2023. [Used for: §3.3.2]
- [Efficient Large-Scale Language Model Training on GPU Clusters](https://arxiv.org/abs/2104.04473) — Narayanan et al., SC 2021. [Used for: §3.9.5]
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — Sennrich et al., ACL 2016. [Used for: §3.4]
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) — Korthikanti et al., MLSys 2023. [Used for: §3.9.4]
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — Kaplan et al., 2020. [Used for: §3.3.1]
- [Scaling Laws for Optimal Data Mixtures](https://machinelearning.apple.com/research/optimal-data-mixtures) — Apple, 2025. [Used for: §3.3.2]
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) — Hoffmann et al., NeurIPS 2022 (Chinchilla). [Used for: §3.3.1]
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — Rajbhandari et al., SC 2020. [Used for: §3.9.5]

### RL

- [A Survey of On-Policy Distillation for Large Language Models](https://arxiv.org/abs/2604.00626) — 2025. [Used for: §7.6]
- [Advantage Collapse in Group Relative Policy Optimization](https://arxiv.org/abs/2605.21125) — 2025. [Used for: §7.5.3]
- [AlphaMath: Process Reward Model for Mathematical Reasoning](https://arxiv.org/abs/2405.03548) — Chen et al., 2024. [Used for: §7.9]
- [From Reasoning to Agentic: Credit Assignment in Reinforcement Learning](https://arxiv.org/abs/2604.09459) — 2025. [Used for: §7.5.3]
- [GRPO is Secretly a Process Reward Model](https://arxiv.org/abs/2509.21154) — 2025. [Used for: §7.5.3, §7.9]
- [GVPO: Group Variance Policy Optimization](https://openreview.net/forum?id=cCYUFaR6En) — 2025. [Used for: §7.5.4]
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) — Lightman et al., 2023 (OpenAI PRM). [Used for: §7.9]
- [MO-GRPO: Mitigating Reward Hacking of Group Relative Policy Optimization](https://arxiv.org/abs/2509.22047) — 2025. [Used for: §7.5.3]
- [Math-Shepherd: Verify and Reinforce LLMs Step-by-Step without Human Annotations](https://arxiv.org/abs/2312.08935) — Wang et al., 2024. [Used for: §7.9]
- [OPD+: Rethinking the Advantage Design for On-Policy Distillation](https://arxiv.org/abs/2606.01039) — 2026. [Used for: §7.6.3]
- [OpenR: An Open Source Framework for Advanced Math Reasoning with Process Rewards](https://arxiv.org/abs/2410.13742) — Luo et al., 2024. [Used for: §7.9]
- [Qwen2.5-Math: Open Mathematical Language Models](https://arxiv.org/abs/2409.12122) — Qwen Team, 2024. [Used for: §7.9]
- [SPIN: Self-Play Fine-Tuning Makes Language Models Better](https://arxiv.org/abs/2404.00635) — Chen et al., 2024. [Used for: §7.9]

### SFT

- [Alpaca: A Strong, Replicable Instruction-Following Model](https://crfm.stanford.edu/2023/03/13/alpaca.html) — Taori et al., 2023. [Used for: §6.2.1]
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) — Zheng et al., NeurIPS 2023. [Used for: §6.7.1]
- [Orca: Progressive Learning from Complex Explanation Traces of GPT-4](https://arxiv.org/abs/2306.02707) — Mukherjee et al., 2023. [Used for: §6.2.5]
- [Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models](https://arxiv.org/abs/2401.01335) — Chen et al., 2024. [Used for: §6.3.3]
- [Self-Rewarding Language Models](https://arxiv.org/abs/2401.10020) — Yuan et al., 2024. [Used for: §6.3.3]
- [Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370) — 2025. [Used for: §6.6.4]
- [The Best Instruction-Tuning Data are Those That Fit](https://arxiv.org/abs/2502.04194) — 2025. [Used for: §6.2.4]
- [WizardLM: Empowering Large Language Models to Follow Complex Instructions](https://arxiv.org/abs/2304.12244) — Xu et al., 2023. [Used for: §6.2.5]

### 分布式训练

- [DeepSpeed Documentation](https://www.deepspeed.ai/) — Microsoft. [Used for: §8.3]
- [MegaScale-MoE: Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production](https://arxiv.org/abs/2505.11432) — 2025. [Used for: §8.8.4, §8.9]
- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) — Shoeybi et al., NeurIPS 2019. [Used for: §8.4, §8.5]
- [Optimizing Communication for Mixture-of-Experts Training with Hybrid Expert Parallel](https://developer.nvidia.com/blog/optimizing-communication-for-mixture-of-experts-training-with-hybrid-expert-parallel/) — NVIDIA. [Used for: §8.9.3]
- [PyTorch FSDP Documentation](https://pytorch.org/docs/stable/fsdp.html) — PyTorch. [Used for: §8.7]
- [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01801) — Liu et al., 2023. [Used for: §8.6.2]

### 大模型基础结构

- [Are Sixteen Heads Really Better than One?](https://arxiv.org/abs/1905.10650) — Michel et al., NeurIPS 2019. [Used for: §2.2.4]
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — DeepSeek-AI, 2024. [Used for: §2.2.6, §2.6.4, §2.6.5]
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) — DeepSeek-AI, 2025/2026. [Used for: §2.2.7, §2.5.3, §2.6.5]
- [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066) — DeepSeek-AI, ACL 2024. [Used for: §2.6.4]
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) — Shazeer, 2019. [Used for: §2.2.5]
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) — Dao, 2023. [Used for: §2.2.8]
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) — Dao et al., NeurIPS 2022. [Used for: §2.2.8]
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) — Shazeer, 2020. [Used for: §2.4.6, §2.4.7]
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) — Ainslie et al., EMNLP 2023. [Used for: §2.2.5]
- [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415) — Hendrycks & Gimpel, 2016. [Used for: §2.4.4]
- [LLaMA 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288) — Touvron et al., 2023. [Used for: §2.7]
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) — Touvron et al., 2023. [Used for: §2.4.2, §2.4.7]
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) — Brown et al., NeurIPS 2020 (GPT-3). [Used for: §2.1.2]
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — Radford et al., OpenAI 2018/2019 (GPT/GPT-2). [Used for: §2.1.2]
- [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311) — Chowdhery et al., JMLR 2022. [Used for: §2.4.2, §2.4.7]
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) — Bai et al., 2024. [Used for: §2.7]
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — Su et al., 2021. [Used for: §2.3.2]
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) — Zhang & Sennrich, NeurIPS 2019. [Used for: §2.5.1]
- [Searching for Activation Functions](https://arxiv.org/abs/1710.05941) — Ramachandran et al., 2017. [Used for: §2.4.5]
- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961) — Fedus et al., ICML 2022. [Used for: §2.6.3]
- [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409) — Press et al., ACL 2021. [Used for: §2.3.3]
- [What Does BERT Look At? An Analysis of BERT's Attention](https://arxiv.org/abs/1906.04341) — Clark et al., ACL 2019. [Used for: §2.2.4]

### 常用算法细讲

- [SentencePiece: A simple and language independent subword tokenizer](https://arxiv.org/abs/1808.06226) — Kudo & Richardson, 2018. [§11.4.2]
- [Subword Regularization: Improving Neural Network Translation Models](https://arxiv.org/abs/1804.10959) — Kudo, ACL 2018. [§11.4.2]

### 推理

- [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978) — Lin et al., MLSys 2024. [§9.4.3 AWQ]
- [DFlash: Efficient Draft Model for Speculative Decoding](https://arxiv.org/abs/2602.06036) — 2025. [§9.3.2 DFlash]
- [DeepSpec: Full-stack Codebase for Speculative Decoding](https://github.com/deepseek-ai/DeepSpec) — DeepSeek, 2025. [§9.3.2 DSpark, §9.7.4]
- [Eagle3: Feature-Drafting for Efficient Inference](https://arxiv.org/abs/2503.01840) — Li et al., 2025. [§9.3.2 Eagle3]
- [Eagle: Speculative Decoding with Feature-Level Drafting](https://arxiv.org/abs/2401.15077) — Li et al., 2024. [§9.3.2 Eagle]
- [GPTQ: Accurate Post-Training Quantization](https://arxiv.org/abs/2210.17323) — Frantar et al., ICLR 2023. [§9.4.3 GPTQ]
- [H2O: Heavy-Hitter Oracle for Efficient Generative Inference](https://arxiv.org/abs/2306.14048) — Zhang et al., 2023. [§9.6.2]
- [Medusa: Simple LLM Inference Acceleration Framework](https://arxiv.org/abs/2401.10774) — Cai et al., 2024. [§9.3.2 Medusa]
- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) — Zheng et al., 2024. [§9.7.3]
- [Self-Speculative Decoding via Early Exit](https://arxiv.org/abs/2307.14111) — Zhang et al., 2023. [§9.3.2]
- [SmoothQuant: Accurate and Efficient Post-Training Quantization](https://arxiv.org/abs/2211.10438) — Xiao & Lin, ICML 2023. [§9.4.3 SmoothQuant]
- [SnapKV: LLM Knows What You are Looking For](https://arxiv.org/abs/2404.14469) — Li et al., 2024. [§9.6.2]
- [StreamingLLM: Efficient Streaming Language Models](https://arxiv.org/abs/2309.17453) — Xiao et al., 2023. [§9.6.2]
- [YaRN: Efficient Context Window Extension of LLMs](https://arxiv.org/abs/2309.00071) — Peng et al., 2023. [§9.6.1]
- [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — Kwon et al., SOSP 2023. [§9.7.1]

### 数学基础

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al., NeurIPS 2017. [1.1.4 注意力中的线性代数]
- [Cross-Entropy, Negative Log-Likelihood, and Perplexity](https://eli.thegreenplace.net/2020/cross-entropy-negative-log-likelihood-and-perplexity/) — Eli Bendersky. [1.2.2 PPL 推导]
- [Decoupled Weight Decay Regularization (AdamW)](https://arxiv.org/abs/1711.05101) — Loshchilov & Hutter, ICLR 2019. [1.4.1 AdamW]
- [Deep Learning](https://www.deeplearningbook.org/) — Goodfellow, Bengio & Courville, MIT Press 2016. [全书参考]
- [DeepSeek-V2: Multi-Head Latent Attention](https://arxiv.org/abs/2405.04434) — DeepSeek-AI, 2024. [1.1.2 MLA 低秩压缩]
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) — Rafailov et al., NeurIPS 2023. [1.4.4 DPO 解析解]
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — Hu et al., ICLR 2022. [1.1.2 低秩近似]
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) — Schulman et al., 2017. [1.2.4 重要性采样]
- [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983) — Loshchilov & Hutter, ICLR 2017. [1.4.2 Cosine Decay]
- [Speech and Language Processing (3rd ed.)](https://web.stanford.edu/~jurafsky/slp3/) — Jurafsky & Martin. [1.2.2 MLE → CE → PPL]
- [The Softmax Function and Its Derivative](https://eli.thegreenplace.net/2016/the-softmax-function-and-its-derivative/) — Eli Bendersky. [1.5.2 Softmax 梯度]
- [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155) — Ouyang et al., NeurIPS 2022. [1.4.4 KL 约束]

### 框架指南

- [HuggingFace Transformers Documentation](https://huggingface.co/docs/transformers/) — Hugging Face. [Used for: §12.2]
- [MS-Swift GitHub](https://github.com/modelscope/ms-swift) — ModelScope Community. [Used for: §12.8]
- [OpenRLHF GitHub](https://github.com/OpenRLHF/OpenRLHF) — OpenRLHF Community. [Used for: §12.5]
- [vLLM Documentation](https://docs.vllm.ai/) — vLLM Team. [Used for: §12.6]

---

> 本索引由各章节参考来源自动聚合生成。
