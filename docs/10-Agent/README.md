# 10 Agent 与大模型应用

> Agent 系统架构、主流框架原理与评测基准。

---

## 10.1 什么是 LLM Agent

Agent（智能体）是以大语言模型为"大脑"，通过感知环境、规划行动、调用工具、记忆上下文，自主完成复杂任务的系统。

### 10.1.1 Agent vs 简单 LLM 调用

| 维度 | 简单 LLM 调用 | Agent 系统 |
|------|--------------|-----------|
| 交互方式 | 单轮 Q&A | 多步循环（loop），可扩展 |
| 工具使用 | 无 | 可调用代码解释器、搜索、Shell、API 等 |
| 规划能力 | 无 | 可分解任务、制定计划、动态调整 |
| 记忆 | 无（每次独立） | 短期（会话上下文）+ 长期（持久化记忆） |
| 自主性 | 被动响应 | 主动执行、自我纠错、持续迭代 |

### 10.1.2 Agent 的核心架构模式

所有现代 Agent 系统共享一个核心循环（agent loop）：

```
while task_not_complete:
    observation = perceive_environment()
    thought = reason_about(observation, history, tools)
    action = decide_action(thought)
    result = execute_action(action)
    history.append(thought, action, result)
```

这个循环的五个核心设计维度是：

| 维度 | 关键问题 | 设计空间 |
|------|---------|---------|
| **Agent Loop** | 何时停止？如何容错？如何恢复？ | 简单 while → 事件驱动 → 有状态机 |
| **工具系统** | 工具如何定义、发现、执行？ | 函数注册 → MCP 协议 → 动态工具生成 |
| **状态管理** | 上下文窗口满了怎么办？ | 滑动窗口 → 摘要压缩 → 分层记忆 |
| **规划系统** | 如何分解和排序子任务？ | ReAct → Plan & Execute → Tree-of-Thought |
| **安全护栏** | 如何防止越权操作？ | 工具权限 → 人工确认 → 沙箱执行 |

---

## 10.2 Claude Code 架构深度分析

Claude Code 是 Anthropic 推出的终端原生 coding agent。2026 年 3 月，其约 512,000 行 TypeScript 源码意外泄露（因 npm 包中包含 60MB 调试文件），引发了社区对 agent 系统架构的广泛研究。以下分析基于 VILA-Lab 的逆向工程论文 [2604.14228] 和社区研究成果。

### 10.2.1 架构总览：五层 Harness

Claude Code 的核心不是模型能力，而是 **Harness（框架层）**——一个精密的执行系统，将模型能力安全地嵌入终端环境。社区将其架构总结为五层：

```
┌─────────────────────────────────────────────────┐
│  ① 工具层 (Tool Layer)                           │
│  ┌─────────────────────────────────────────────┐ │
│  │  Read/Edit/Search/Grep/Bash/Glob 等 ~20 个  │ │
│  │  预定义工具，每个工具精确限定 action space     │ │
│  └─────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────┤
│  ② 状态管理层 (State Management)                 │
│  ┌─────────────────────────────────────────────┐ │
│  │  上下文窗口管理 → Token 预算跟踪              │ │
│  │  对话历史 → 滑动窗口 + 摘要压缩                │ │
│  │  文件状态 → 脏文件追踪、diff 缓存               │ │
│  └─────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────┤
│  ③ 安全层 (Safety Layer)                         │
│  ┌─────────────────────────────────────────────┐ │
│  │  Tool Permission → 每次工具调用的权限确认      │ │
│  │  Undercover Mode → 防止泄露内部代号            │ │
│  │  Approval Gate → 高风险操作的二次确认           │ │
│  └─────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────┤
│  ④ 上下文管理层 (Context Manager)                 │
│  ┌─────────────────────────────────────────────┐ │
│  │  自动读取 CLAUDE.md / .claude/ 作为项目上下文  │ │
│  │  CLAN（Claude 局域网）→ 持久化项目知识          │ │
│  │  三層记忆系统：inline → memory.md → 持久化存储   │ │
│  └─────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────┤
│  ⑤ 执行层 (Execution Layer)                      │
│  ┌─────────────────────────────────────────────┐ │
│  │  后台子代理（idle 时自动更新文档）              │ │
│  │  Git 操作管理 → 自动 commit 规划               │ │
│  │  错误恢复 → 检测失败后自动回退重试               │ │
│  └─────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────┘
```

### 10.2.2 十三项设计原则

VILA-Lab 的论文从 5 项 Human Values 推导出 13 项设计原则：

| Human Value | 设计原则 |
|-------------|---------|
| **人类决策权威** | 1. 每次工具调用前请求确认；2. 用户可以随时打断、修改、拒绝 |
| **安全与可靠** | 3. 精确限定的工具接口；4. 沙箱化命令执行；5. 不可逆操作设确认门 |
| **可靠执行** | 6. 幂等操作优先；7. 自动错误恢复；8. 渐进式提交（小步快跑） |
| **能力放大** | 9. 后台预加载；10. 持续的自我优化代码库（空闲时自动读文件更新文档） |
| **上下文适应** | 11. 项目上下文文件（CLAUDE.md）；12. 分层记忆系统；13. 自适应窗口管理 |

### 10.2.3 三層记忆系统

Claude Code 的记忆架构被认为是一个重要创新：

1. **Inline**（当前对话）：直接写在 system prompt 中的短期指令
2. **memory.md**（工作记忆）：指针索引文件，记录哪些信息已持久化、哪些需要补充
3. **持久化存储**（长期记忆）：文件系统中的结构化知识，跨会话保留

关键的 self-healing 机制：当 Claude Code 空闲时，会自动触发子代理阅读文件、更新文档——把"维护项目知识"变成后台任务。

（参考：VILA-Lab, 2026, "Dive into Claude Code: The Design Space of Today's and Future AI Agent Systems" [2604.14228]；Engineer's Codex 深度分析；Ken Huang 的 10 个设计模式分析）

---

## 10.3 Hermes Agent 架构分析

Hermes Agent 是 Nous Research 开发的开源 agent 系统，其核心理念是**自我改进的学习循环**。

### 10.3.1 核心架构

```
┌─────────────────────────────────────────────────┐
│  ① Agent Loop (单 Agent 持久循环)                 │
│  ┌─────────────────────────────────────────────┐ │
│  │  单层 while 循环：观察 → 思考 → 行动 → 反馈    │ │
│  │  无编排层、无 swarm → 设计极简                │ │
│  └─────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────┤
│  ② 技能系统 (Skill System)   ★ 核心创新           │
│  ┌─────────────────────────────────────────────┐ │
│  │  运行时发现 → 从经验中自动创建技能 (SKILL.md)   │ │
│  │  动态加载 → 按需加载相关技能到 context          │ │
│  │  技能优化 → 使用中发现缺失时自动补全             │ │
│  └─────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────┤
│  ③ 多平台桥接 (Multi-platform Bridge)             │
│  ┌─────────────────────────────────────────────┐ │
│  │  同一 agent 逻辑对接到 Telegram/WeChat/Discord│ │
│  │  CLI / SSH / 桌面多种运行模式                  │ │
│  │  消息路由 → "从微信收到请求，回复到Telegram"     │ │
│  └─────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────┤
│  ④ 工具系统 (Tool System)                        │
│  ┌─────────────────────────────────────────────┐ │
│  │  Hermes 内置工具：文件/终端/搜索/浏览器/委托    │ │
│  │  MCP 协议支持 → 可接入外部 MCP server 的工具   │ │
│  │  工具按需注册 → 非全局加载，减少 token 开销     │ │
│  └─────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────┤
│  ⑤ 记忆系统 (Memory System)                      │
│  ┌─────────────────────────────────────────────┐ │
│  │  持久化 memory → user profile + task notes   │ │
│  │  会话搜索 → FTS5 全文检索历史对话              │ │
│  │  自动裁剪 → 60 秒超时清理释放上下文             │ │
│  └─────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────┘
```

### 10.3.2 Hermes 的核心创新：学习循环

与 Claude Code 强调"安全精确的 harness"不同，Hermes 的独特价值在于 **Learning Loop**：

```
用户完成任务 → agent 反思过程
  → 发现重复模式 → 自动创建 SKILL.md
  → 下次遇到类似任务 → 加载 skill 优化行为
  → 运行中发现 skill 过时 → 自动补全修正
```

这种设计让 Hermes 具备**跨会话的能力进化**——用得越多，对用户的工作方式越了解。

### 10.3.3 Hermes vs OpenClaw vs Claude Code

| 维度 | Hermes Agent | OpenClaw | Claude Code |
|------|-------------|----------|-------------|
| **开源** | ✅ 完全开源 (MIT) | ✅ 完全开源 | ❌ 闭源（源码泄露可参考） |
| **核心哲学** | 学习循环 + 自我改进 | 独立开放 agent 系统 | 安全 harness + 精确执行 |
| **Agent Loop** | 单层 while，极简 | 模块化可定制 | 五层 harness 高度工程化 |
| **记忆系统** | 持久化 memory + 会话搜索 | 自实现持久化记忆 | 三層記憶 (inline/memory.md/持久化) |
| **工具系统** | 内置工具 + MCP 协议 | 插件式工具架构 | 预定义 ~20 个精确工具 |
| **技能系统** | ✅ 运行时自创建/优化 | ❌ 无 | ❌ 无（但有 project context） |
| **多平台** | ✅ 原生多平台 (Telegram/WeChat/CLI) | ❌ CLI 为主 | ❌ CLI 为主 |
| **子代理** | ✅ delegate_task（受控委托） | 有 | ✅ 后台 idle 子代理 |
| **学习能力** | ⭐⭐⭐⭐⭐ 跨会话持续学习 | ⭐⭐ 固定行为 | ⭐⭐⭐ 项目级 context 适应 |

**关键差异总结**：
- **Claude Code** 赢在 Harness 的工程完整度（安全、权限、恢复机制最成熟）
- **Hermes** 赢在 Learning Loop——是目前唯一能在运行时自建技能、跨会话进化的 agent
- **OpenClaw** 作为开源参考实现，提供了模块化可定制的 agent 框架

（参考：Nous Research, "Hermes Agent Documentation" [hermes-agent.nousresearch.com]；VILA-Lab [2604.14228]）

---

## 10.4 Agent 框架全景

### 10.4.1 LangChain / LangGraph

LangChain 是最广泛使用的 agent 开发框架，提供完整的工具链：

- **LangChain Core**：基础的 LLM 调用、Prompt 模板、工具接口
- **LangGraph**：有状态的 agent 图（StateGraph），支持分支、循环和条件跳转
- **LangSmith**：调试、测试、监控 agent 行为
- **LangServe**：将 agent 部署为 API

核心概念：
- **Tool**：任何函数都可以包装为 agent 可调用的工具
- **AgentExecutor**：ReAct 风格的 agent loop
- **Memory**：ConversationBufferMemory、SummaryMemory 等
- **Runnable**：可组合的执行链

### 10.4.2 OpenClaw

OpenClaw 是一个独立的开源 agent 框架，设计定位与 Claude Code 类似但完全开源。其架构核心理念：

- **模块化的 agent loop**：可替换 planner、executor、memory 组件
- **持久化记忆**：自实现的记忆系统，支持跨会话的状态保留
- **工具即函数**：与 LangChain 类似的工具注册模式
- **CLI 原生**：终端环境的一等公民，强调 shell 集成

### 10.4.3 MCP 协议（Model Context Protocol）

MCP 是 Anthropic 提出的 agent 工具互操作协议，正逐步成为行业标准。核心设计：

```
Agent ←→ MCP Client ←→ MCP Server ←→ 外部工具/数据源
```

- 标准化的工具发现（list_tools）和调用（call_tool）
- 通过 stdio 或 HTTP 传输，语言无关
- 已有官方 SDK：Python、TypeScript、Java、Kotlin
- 支持的 server 生态持续扩大：数据库、文件系统、Web API……

Hermes Agent 原生支持 MCP 协议，可以接入任何 MCP server 提供的工具。

（参考：MCP 官方规范 [modelcontextprotocol.io]）

---

## 10.5 Agent 评测基准

评估 agent 能力比评估 LLM 单模型复杂得多——不仅看模型智力，还看工具使用、规划、容错和长程任务执行能力。

### 10.5.1 主要基准一览

| 基准 | 年份 | 评估维度 | 任务类型 | 规模 | 特点 |
|------|------|---------|---------|------|------|
| **SWE-bench** | 2023 | 代码修复 | GitHub Issue → Patch | 2,294 实例 | 行业标准，使用最广 |
| **SWE-bench Verified** | 2024 | 代码修复 | 人工验证子集 | 500 实例 | 质量更高，噪声更少 |
| **SWE-bench Pro** | 2025 | 代码修复 | 更高质量标注 | — | 修复了原版的标注错误 |
| **Terminal-Bench** | 2025 | 终端任务 | 配置/部署/调试 | 89 任务 | 真实终端环境，需多步工具 |
| **Terminal-Bench 2.0** | 2026 | 终端任务 | 更难 + 里程碑验证 | 89+ | 过程级评估，不只是最终结果 |
| **GAIA** | 2023 | 通用助手 | 多步推理 + 工具调用 | 466 问答 | Meta 提出，覆盖广泛 |
| **WebArena** | 2024 | 网页导航 | 电商/论坛/CMS | 812 任务 | 模拟真实网站环境 |
| **OSWorld** | 2024 | 操作系统 | 跨应用操作 | 369 任务 | 需要 GUI + 命令行 |
| **Tau-Bench** | 2024 | 对话规划 | 客服/订餐 | 多轮对话 | 评估对话中的规划能力 |
| **Aider Polyglot** | 2025 | 多语言编码 | 编辑/重构 | 多种语言 | 评估跨语言编码能力 |

### 10.5.2 SWE-bench 详解

SWE-bench 是最具影响力的 agent 编码基准，由普林斯顿大学团队开发。方法：

1. 从真实 GitHub 仓库中提取 Issue + 对应的 PR（合并后的 patch 作为 ground truth）
2. 给 agent 提供：仓库代码 + Issue 描述
3. agent 产出 patch
4. 评估：patch 是否通过测试（与 ground truth 的测试集对比）

**2024-2026 年得分趋势**：
```
2024 Q1: Claude 3.5 Sonnet ~30%
2024 Q3: SWE-agent ~40%
2025 Q1: Claude 4 Sonnet ~60%
2025 Q3: SOTA 达 ~74%（mini-SWE-agent 100 行代码实现）
2026 Q1: SOTA 突破 80%
```

**SWE-bench 的争议与改进**：
- 原版存在标注错误，**SWE-bench Verified** 修正了 500 个高质量实例
- 有团队发现可以利用 benchmark 取巧（如直接输出常见的 commit message 模式）
- **SWE-bench Pro** 进一步提高了标注质量
- 2026 年有研究发现 8 个主流 agent benchmark 存在系统性瑕疵，包括数据泄露

### 10.5.3 Terminal-Bench 详解

Terminal-Bench（2601.11868）更注重**真实的工程环境**：

- **任务类型**：配置 legacy 系统、部署服务、调试复杂 bug、搭建 CI/CD 等
- **评估方式**：检查终端中的过程状态（文件是否创建、服务是否运行、配置是否正确）
- **Terminal-Bench 2.0** 引入了里程碑级别验证，不只看最终结果
- **v2.1** 增加了人工验证减少误判

这是目前最能反映"一个工程师在终端上日常做什么"的基准。

### 10.5.4 评估 agent 的独特挑战

1. **结果（outcome）vs 过程（process）**：两个 agent 都通过了测试，但一个用了 2 步、一个用了 20 步——如何公平比较？
2. **环境一致性**：agent 的运行环境（Python 版本、依赖版本、网络条件）不同，结果可能大不同
3. **成本度量**：高分不一定代表高效——有些 agent 通过大量 API 调用试错来"蒙对"
4. **数据泄露**：如果训练数据包含 benchmark 的测试用例，得分就会虚高
5. **工具依赖**：agent 得分在很大程度上取决于可用的工具集，而不仅仅是模型能力

### 10.5.5 如何选择基准

| 你要评估…… | 推荐基准 |
|-----------|---------|
| 代码修复能力 | SWE-bench Verified / SWE-bench Pro |
| 终端操作能力 | Terminal-Bench 2.0 |
| 综合 agent 能力 | GAIA |
| 网页自动化 | WebArena |
| 多轮对话规划 | Tau-Bench |
| 跨语言编码 | Aider Polyglot |

（参考：SWE-bench [swebench.com]；Terminal-Bench [2601.11868]；GAIA；"How We Broke Top AI Agent Benchmarks" [moogician.github.io]）

---

## 10.6 Agent 系统的未来方向

1. **Harness > Model**（Claude Code 泄露的启示）：在 agent 系统中，框架层的工程投入比模型选择更重要。Claude Code 只用标准 Claude 模型，但通过精密 harness 实现了远超简单调用的效果。
2. **Learning Loop 成为差异化**：Hermes 证明了跨会话学习的重要性。下一个差异化点不是"哪个模型更强"，而是"哪个 agent 更了解你的工作方式"。
3. **工具互操作标准化**：MCP 协议、OpenAPI 规范等的融合，将让 agent 可以"即插即用"任何服务。
4. **从编码到全行业**：agent 正在从 coding 场景扩展到生物信息、金融、法律等垂直领域。
5. **评测需要进化**：terminal-bench 2.0 和 process-level 评估代表了评测从"能否完成"向"如何完成"的进化方向。

---

## 参考来源

- [Dive into Claude Code: The Design Space of Today's and Future AI Agent Systems](https://arxiv.org/abs/2604.14228) — VILA-Lab, 2026. [Used for: §10.2]
- [Hermes Agent Documentation](https://hermes-agent.nousresearch.com/docs/) — Nous Research. [Used for: §10.3]
- [Model Context Protocol Specification](https://modelcontextprotocol.io) — Anthropic. [Used for: §10.4.3]
- [SWE-bench: Can Language Models Resolve Real-world GitHub Issues?](https://arxiv.org/abs/2310.06770) — Jimenez et al., ICLR 2024. [Used for: §10.5.2]
- [Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in the Terminal](https://arxiv.org/abs/2601.11868) — 2025. [Used for: §10.5.3]
- [GAIA: A General AI Assistant Benchmark](https://arxiv.org/abs/2311.12983) — Mialon et al., 2023. [Used for: §10.5.1]
- [WebArena: A Realistic Web Environment for Building Autonomous Agents](https://arxiv.org/abs/2307.13854) — Zhou et al., ICLR 2024. [Used for: §10.5.1]
- [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](https://arxiv.org/abs/2404.07972) — Xie et al., NeurIPS 2024. [Used for: §10.5.1]
- [How We Broke Top AI Agent Benchmarks: And What Comes Next](https://moogician.github.io/blog/2026/trustworthy-benchmarks-cont/) — 2026. [Used for: §10.5.2]
- [The Claude Code Leak: 10 Agentic AI Harness Patterns](https://kenhuangus.substack.com/p/the-claude-code-leak-10-agentic-ai) — Ken Huang, 2026. [Used for: §10.2]
- [SWE-bench Leaderboard](https://www.swebench.com/) — SWE-bench Team. [Used for: §10.5.2]
