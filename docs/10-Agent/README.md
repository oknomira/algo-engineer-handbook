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

## 10.2 Agent 基础范式

在深入具体系统和产品之前，必须先理解 Agent 的几种基础范式。这些范式是后续所有复杂 Agent 系统（Claude Code、Hermes、Devin 等）的构建基石。

### 10.2.1 Function Calling Agent

Function Calling（函数调用）是最基础、最通用的 Agent 范式。核心思想：LLM 输出**结构化的函数调用指令**（函数名 + 参数），由外部系统执行后将结果返回给 LLM，LLM 再根据结果继续推理或生成最终回复。

```
┌─────────────────────────────────────────────┐
│              Function Calling Loop           │
│                                             │
│   User Query ──▶ LLM ──▶ Function Call?     │
│                    ▲           │            │
│                    │           ▼            │
│                    │      Execute Tool      │
│                    │           │            │
│                    │           ▼            │
│                    └──── Tool Result         │
│                                             │
│   LLM generates final text response         │
└─────────────────────────────────────────────┘
```

**OpenAI Function Calling 示例**：

```python
import openai

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "获取指定城市的天气",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名"}
            },
            "required": ["city"]
        }
    }
}]

response = openai.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
    tools=tools,
    tool_choice="auto"
)
# LLM 返回 tool_call，而非文本
tool_call = response.choices[0].message.tool_calls[0]
# → function.name = "get_weather", arguments = '{"city": "北京"}'

# 执行工具，结果返回 LLM
result = execute_get_weather("北京")
messages.append({"role": "tool", "content": result, "tool_call_id": tool_call.id})
final = openai.chat.completions.create(model="gpt-4o", messages=messages)
```

**关键设计选择**：

| 设计点 | 选项 | 说明 |
|--------|------|------|
| 工具定义方式 | JSON Schema / Python docstring / MCP | JSON Schema 最通用，MCP 正在成为标准 |
| 调用模式 | `tool_choice="auto"` / `"required"` / `"none"` | auto 让模型判断是否需要工具 |
| 并行调用 | 支持 / 不支持 | GPT-4o/Claude 3.5+ 支持一次返回多个 tool_call |
| 错误处理 | 重试 / 降级 / 向用户求助 | 常见策略：tool 返回错误消息，LLM 自行修正参数后重试 |

### 10.2.2 ReAct Agent

ReAct（**Re**asoning + **Act**ing）由 Yao et al. (2022) 提出，是影响最深远的 Agent 范式。核心循环：**Thought → Action → Observation → Thought → ...**

```
┌──────────────────────────────────────────────────┐
│                ReAct Loop                         │
│                                                  │
│  ┌──────────┐    ┌──────────┐    ┌────────────┐  │
│  │ Thought  │───▶│  Action  │───▶│ Observation│  │
│  │ 思考下一步 │    │ 执行工具  │    │ 观察结果    │  │
│  └──────────┘    └──────────┘    └────────────┘  │
│        ▲                              │          │
│        └──────────────────────────────┘          │
│              反馈循环，直到任务完成                 │
└──────────────────────────────────────────────────┘
```

**ReAct 的关键特征**：

1. **Thought（思考）**：模型在每次行动前显式写出推理过程——"我需要先查天气，然后根据天气决定是否带伞"
2. **Action（行动）**：执行具体操作——搜索、计算、调用 API
3. **Observation（观察）**：获取行动结果，作为下一步推理的输入

**ReAct Prompt 示例**（LangChain 风格）：

```
You are an assistant that can use tools. Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [search, calculator]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Question: 2024年奥运会金牌最多的国家是哪个？该国的GDP是多少？
Thought: 我需要先搜索2024年奥运会金牌最多的国家
Action: search
Action Input: 2024年奥运会金牌最多国家
Observation: 2024年巴黎奥运会金牌最多的是美国，共获得40枚金牌
Thought: 现在我需要查询美国的GDP
Action: search
Action Input: 美国2024年GDP
Observation: 美国2024年GDP约为29.2万亿美元
Thought: I now know the final answer
Final Answer: 2024年奥运会金牌最多的是美国（40枚金牌），其2024年GDP约为29.2万亿美元。
```

**ReAct vs 纯 Function Calling**：

| 维度 | ReAct | 纯 Function Calling |
|------|-------|-------------------|
| 推理可见性 | 显式 Thought，可审计 | 隐式推理，不可见 |
| 多步复杂度 | 天然支持链式推理 | 需额外编排逻辑 |
| Token 消耗 | 较高（Thought 占 token） | 较低 |
| 容错性 | 观察后可调整策略 | 需预设错误处理 |
| 典型实现 | LangChain AgentExecutor | OpenAI tool_choice |

### 10.2.3 Plan-and-Execute Agent

Plan-and-Execute（先规划后执行）将 Agent 的任务分解为**规划阶段**和**执行阶段**，适合需要多步完成、有时间跨度的复杂任务。

```
┌─────────────────────────────────────────────────┐
│           Plan-and-Execute                      │
│                                                 │
│  Phase 1: PLAN                                  │
│    User Goal ──▶ LLM ──▶ [Step1, Step2, Step3]  │
│                                                 │
│  Phase 2: EXECUTE                               │
│    For each Step:                               │
│      Execute Step ──▶ Observe Result            │
│      If failed → Replan affected steps          │
│                                                 │
│  Phase 3: VERIFY                                │
│    Check all steps done → Final Answer          │
└─────────────────────────────────────────────────┘
```

**实现示例**（简化版）：

```python
def plan_and_execute(goal, tools, llm):
    # Phase 1: Plan
    plan_prompt = f"""You are a planner. Break down the goal into steps.
Goal: {goal}
Available tools: {[t['name'] for t in tools]}
Output a JSON list of steps, each with 'description' and 'tool' fields."""
    
    plan = json.loads(llm(plan_prompt))
    
    # Phase 2: Execute with monitoring
    results = []
    for i, step in enumerate(plan):
        result = execute_tool(step['tool'], step['params'])
        results.append(result)
        if is_failed(result):
            remaining = plan[i+1:]
            new_steps = replan(llm, goal, results, remaining, tools)
            plan = plan[:i+1] + new_steps
    
    # Phase 3: Synthesize
    return synthesize(llm, goal, results)
```

**三种范式对比**：

| 范式 | 最适合 | 不适合 |
|------|--------|--------|
| Function Calling | 单轮工具调用、API 集成 | 复杂多步推理 |
| ReAct | 需要推理可见性、探索性任务 | Token 敏感场景 |
| Plan-and-Execute | 多步确定性任务、长时间执行 | 高度不确定的探索任务 |

**实际工程中的混合使用**：现代 Agent（Claude Code、Devin、Hermes）通常混合使用三种范式：
- 高层用 **Plan-and-Execute**：分解 user story 为子任务
- 中层用 **ReAct**：每个子任务内 Thought→Action→Observation
- 底层用 **Function Calling**：具体工具调用用标准 tool_call 协议

---


## 10.3 Agent 评测基准

在深入具体系统之前，首先需要知道如何评估一个 Agent。评估 agent 能力比评估 LLM 单模型复杂得多——不仅看模型智力，还看工具使用、规划、容错和长程任务执行能力。

### 10.3.1 主要基准一览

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

### 10.3.2 SWE-bench 详解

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

### 10.3.3 Terminal-Bench 详解

Terminal-Bench（2601.11868）更注重**真实的工程环境**：

- **任务类型**：配置 legacy 系统、部署服务、调试复杂 bug、搭建 CI/CD 等
- **评估方式**：检查终端中的过程状态（文件是否创建、服务是否运行、配置是否正确）
- **Terminal-Bench 2.0** 引入了里程碑级别验证，不只看最终结果
- **v2.1** 增加了人工验证减少误判

这是目前最能反映"一个工程师在终端上日常做什么"的基准。

### 10.3.4 评估 agent 的独特挑战

1. **结果（outcome）vs 过程（process）**：两个 agent 都通过了测试，但一个用了 2 步、一个用了 20 步——如何公平比较？
2. **环境一致性**：agent 的运行环境（Python 版本、依赖版本、网络条件）不同，结果可能大不同
3. **成本度量**：高分不一定代表高效——有些 agent 通过大量 API 调用试错来"蒙对"
4. **数据泄露**：如果训练数据包含 benchmark 的测试用例，得分就会虚高
5. **工具依赖**：agent 得分在很大程度上取决于可用的工具集，而不仅仅是模型能力

### 10.3.5 如何选择基准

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

## 10.4 Claude Code 架构深度分析

Claude Code 是 Anthropic 推出的终端原生 coding agent。2026 年 3 月，其约 512,000 行 TypeScript 源码意外泄露（因 npm 包中包含 60MB 调试文件），引发了社区对 agent 系统架构的广泛研究。以下分析基于 VILA-Lab 的逆向工程论文 [2604.14228] 和社区研究成果。

### 10.4.1 架构总览：五层 Harness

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

### 10.4.2 十三项设计原则

VILA-Lab 的论文从 5 项 Human Values 推导出 13 项设计原则：

| Human Value | 设计原则 |
|-------------|---------|
| **人类决策权威** | 1. 每次工具调用前请求确认；2. 用户可以随时打断、修改、拒绝 |
| **安全与可靠** | 3. 精确限定的工具接口；4. 沙箱化命令执行；5. 不可逆操作设确认门 |
| **可靠执行** | 6. 幂等操作优先；7. 自动错误恢复；8. 渐进式提交（小步快跑） |
| **能力放大** | 9. 后台预加载；10. 持续的自我优化代码库（空闲时自动读文件更新文档） |
| **上下文适应** | 11. 项目上下文文件（CLAUDE.md）；12. 分层记忆系统；13. 自适应窗口管理 |

### 10.4.3 三層记忆系统

Claude Code 的记忆架构被认为是一个重要创新：

1. **Inline**（当前对话）：直接写在 system prompt 中的短期指令
2. **memory.md**（工作记忆）：指针索引文件，记录哪些信息已持久化、哪些需要补充
3. **持久化存储**（长期记忆）：文件系统中的结构化知识，跨会话保留

关键的 self-healing 机制：当 Claude Code 空闲时，会自动触发子代理阅读文件、更新文档——把"维护项目知识"变成后台任务。

（参考：VILA-Lab, 2026, "Dive into Claude Code: The Design Space of Today's and Future AI Agent Systems" [2604.14228]；Engineer's Codex 深度分析；Ken Huang 的 10 个设计模式分析）

---

## 10.5 Hermes Agent 架构分析

Hermes Agent 是 Nous Research 开发的开源 agent 系统，其核心理念是**自我改进的学习循环**。

### 10.5.1 核心架构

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

### 10.5.2 Hermes 的核心创新：学习循环

与 Claude Code 强调"安全精确的 harness"不同，Hermes 的独特价值在于 **Learning Loop**：

```
用户完成任务 → agent 反思过程
  → 发现重复模式 → 自动创建 SKILL.md
  → 下次遇到类似任务 → 加载 skill 优化行为
  → 运行中发现 skill 过时 → 自动补全修正
```

这种设计让 Hermes 具备**跨会话的能力进化**——用得越多，对用户的工作方式越了解。

（参考：Nous Research, "Hermes Agent Documentation" [hermes-agent.nousresearch.com]；VILA-Lab [2604.14228]）

---

## 10.6 OpenClaw 架构分析

OpenClaw 是一个独立的开源 agent 框架，设计定位与 Claude Code 类似但完全开源。其架构深度分析如下。

**Agent Loop 设计**：

与 Claude Code 的五层 harness 和 Hermes 的单层 while 循环不同，OpenClaw 采用**模块化可替换**的 agent loop 架构：

```
┌─────────────────────────────────────────────────┐
│  Planner (可替换)                                │
│  ┌─────────────────────────────────────────────┐ │
│  │  ReAct / Plan-Execute / Tree-of-Thought     │ │
│  │  运行时选择策略，不同任务用不同 planner       │ │
│  └─────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────┤
│  Executor (可替换)                               │
│  ┌─────────────────────────────────────────────┐ │
│  │  工具调用引擎 → 统一执行接口                  │ │
│  │  并行/串行调度 → 依赖分析自动决策              │ │
│  └─────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────┤
│  Memory (可替换)                                 │
│  ┌─────────────────────────────────────────────┐ │
│  │  短期记忆 → 对话窗口管理                      │ │
│  │  长期记忆 → 文件持久化，跨会话状态保留          │ │
│  │  可插拔后端 → 本地文件 / 向量数据库            │ │
│  └─────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────┘
```

这种模块化设计使得：
- 不同任务可以选用不同的 planner——简单任务用 ReAct（低延迟），复杂任务用 Plan-Execute（多步规划）
- 记忆后端可以按需替换——本地开发用文件存储，生产环境用向量数据库
- 工具系统通过统一接口注册，支持自定义工具的热插拔

**工具系统**：
工具注册采用函数式模式，任何 Python 函数通过装饰器即可注册为 agent 工具。工具模式使用 JSON Schema 描述参数，与 OpenAI function calling 格式兼容。支持工具分组——不同任务加载不同工具子集，避免"工具爆炸"问题。

**与 Claude Code / Hermes 的差异**：
- 不像 Claude Code 有精密的安全层和权限确认机制——OpenClaw 偏向「信任模型」而非「安全 harness」
- 不像 Hermes 有 Learning Loop 和自动技能创建——OpenClaw 的行为模式是静态的，需人工配置
- 但模块化设计使其成为**研究 agent 架构**的理想平台——可以独立测试不同 planner/executor/memory 组合的效果

（参考：OpenClaw GitHub 仓库；社区分析）

### 三大 Agent 快速对比

在深入技术内幕之前，先做一次高层概览对比：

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

---

## 10.7 Agent 框架与协议全景

了解了三大 Agent 系统后，再看支撑它们的框架和协议生态。

### 10.7.1 LangChain / LangGraph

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

### 10.7.2 MCP 协议深度解析

MCP（Model Context Protocol）由 Anthropic 在 2024.11 开源，正逐步成为 Agent-to-Tool 通信的行业标准。与高层概述不同，本节深入协议实现层面。

**协议栈**：

```
┌──────────────────────────────────────┐
│  Agent (MCP Client)                  │
│  ┌────────────────────────────────┐   │
│  │  tools/list → 发现可用工具     │   │
│  │  tools/call → 调用工具         │   │
│  │  resources/read → 读取数据源   │   │
│  │  prompts/get → 获取提示模板    │   │
│  └────────────────────────────────┘   │
├──────────────────────────────────────┤
│  Transport Layer                     │
│  ┌──────────┬──────────┬──────────┐  │
│  │  stdio   │HTTP+SSE  │WebSocket │  │
│  │ (本地)   │ (远程)   │ (双向)   │  │
│  └──────────┴──────────┴──────────┘  │
├──────────────────────────────────────┤
│  MCP Server                          │
│  ┌────────────────────────────────┐   │
│  │  工具实现 + 资源提供 + 安全管理 │   │
│  └────────────────────────────────┘   │
└──────────────────────────────────────┘
```

**三种 Transport 实现细节**：

| Transport | 启动方式 | 通信机制 | 适用场景 | 限制 |
|-----------|---------|---------|---------|------|
| **stdio** | Agent 启动子进程 (`npx`/`uvx`) | 父进程 stdin/stdout 通信 | 本地工具（filesystem、git、database） | 仅限同机，需安装运行时依赖 |
| **HTTP+SSE** | Agent 连接远程 URL | HTTP POST 请求 + SSE 推送 | 远程服务（企业 API、共享 MCP server） | 需要网络可达，需配置鉴权 |
| **WebSocket** | Agent 建立 WebSocket 连接 | 双向实时消息 | 需要服务端推送的场景 | 实现复杂度高，较少使用 |

**工具发现与调用流程**（以 stdio 为例）：

```
1. Agent 启动 → spawn MCP Server 子进程
2. Initialize 握手：Client ↔ Server 交换能力声明
   → Client: { "capabilities": { "roots": {...} } }
   → Server: { "capabilities": { "tools": {...} } }
3. tools/list → Server 返回工具列表：
   [{ "name": "read_file", "description": "...", "inputSchema": {...} }]
4. Agent 将工具注册到自己的工具注册表 → 名称加前缀 (mcp_{server}_{tool})
5. 用户请求 → LLM 选择工具 → tools/call:
   { "name": "read_file", "arguments": { "path": "/tmp/test.txt" } }
6. Server 返回结果 → Agent 将结果注入上下文 → LLM 继续推理
```

**Hermes Agent 的 MCP 实现**（基于官方参考文档）：

Hermes 内置原生 MCP Client，实现细节如下：

- **连接管理**：每个 MCP Server 作为独立 asyncio Task 在后台 daemon 线程中运行，连接在 Agent 进程生命周期内持久保持
- **自动发现**：启动时调用 `discover_mcp_tools()`，逐个连接配置的 server，调用 `list_tools()` 发现工具，注册到 Hermes 工具注册表
- **断线重连**：连接断开后自动重连，指数退避（1s→2s→4s→8s→16s），最多 5 次重试，上限 60s
- **工具命名**：`mcp_{server_name}_{tool_name}`——名称中的连字符/点自动替换为下划线（LLM API 兼容性）
- **安全设计**：
  - Stdio 服务器**不继承 shell 环境变量**——仅传递安全基线（`PATH`, `HOME`, `USER`, `LANG` 等），防止 credential 泄露
  - 工具调用失败的错误消息中的 credential 模式自动脱敏（`ghp_...`, `sk-...`, `token=` 等）
  - 支持 `sampling/createMessage`——MCP Server 可请求 LLM 推理（Agent-in-the-loop），配有速率限制（max_rpm）和工具循环上限（max_tool_rounds）

**构建 MCP Server 的核心要点**：

1. **工具 Schema 就是 Prompt 工程**——`description` 字段决定了 LLM 能否正确选择该工具。模糊描述导致工具调用错误
2. **超时设计**：每个工具调用需设置超时（Hermes 默认 120s），connect_timeout 独立（默认 60s）
3. **错误处理**：返回结构化错误 `{"error": "..."}` 而非抛异常——Agent 依赖错误信息做错误恢复
4. **幂等性**：工具调用可能被重试，需保证可重入安全

（参考：MCP 官方规范 [modelcontextprotocol.io]；Hermes Agent 原生 MCP 参考文档）

---

## 10.8 Agent 核心技术内幕

前三节从架构层面分析了三大 Agent 系统的设计哲学。本节下沉到实现层面，聚焦决定 Agent 可靠性和效率的核心技术——上下文管理、工具编排、多 Agent 协作。它们是各大 Agent 系统差异化的真正所在。

### 10.8.1 上下文管理与 Token 预算策略

Agent 面临一个根本矛盾：**上下文窗口有限，但 Agent 对话天然无界**。一次典型的长任务可能产生数百轮 LLM 调用，累积数十万 token 的对话历史。如何管理这个矛盾是 Agent 工程的核心问题。

**五类上下文管理策略**：

| 策略 | 原理 | 优点 | 缺点 | 代表实现 |
|------|------|------|------|---------|
| **滑动窗口** | 保留最近 N 轮，丢弃更早的消息 | 实现简单，延迟恒定 | 丢失关键早期上下文 | 最简单的 agent 实现 |
| **摘要压缩** | 对旧消息周期性生成摘要，用摘要替代原文 | 保留语义，减少 token | 摘要可能丢失细节 | Claude Code、Hermes（阈值触发） |
| **重要性剪枝** | 按信息密度对消息打分，保留高分、丢弃低分 | 保留关键决策点 | 评分标准难以定义 | MemGPT/Letta |
| **分层记忆** | Fast cache → Working memory → Long-term storage | 模拟人脑，最灵活 | 实现复杂度高 | Claude Code 三層记忆 |
| **虚拟内存** | Agent 自主决策信息"换页"——哪些留在上下文、哪些存入外部 | 彻底解除窗口限制 | 决策开销大 | MemGPT/Letta |

**Claude Code 的三層记忆实现**：

1. **Inline（内联层）**：当前对话中的短期指令，直接贴在 system prompt 中，存活时间为单次会话
2. **memory.md（工作记忆）**：指针索引文件，位于项目根目录，记录已持久化的信息位置和待补充的缺口——Agent 通过读写此文件进行记忆调度
3. **持久化存储（长期记忆）**：文件系统中的结构化知识文件，跨会话保留，通过 memory.md 中的指针被引用

关键创新是 **self-healing 机制**：当 Claude Code 进入 idle 状态时，自动触发后台子代理——读取项目文件、更新文档、补充缺失的上下文。这让"维护项目知识"从人工行为变成了 Agent 的自动后台任务。

**Hermes 的上下文管理策略**：

Hermes 采用**多策略混合**的方式管理上下文：

1. **压缩触发**：当上下文占用率达到 `compression.threshold`（默认 50%，即窗口用了一半时触发），自动调用辅助 LLM 对旧消息生成摘要，将早期对话压缩为 `compression.target_ratio`（默认 20%，即摘要仅占原始大小的 20%）
2. **Session Search**：基于 SQLite + FTS5 全文索引的历史对话检索——不依赖 LLM，完全免费。三种模式：Discovery（FTS5 关键词搜索）、Scroll（分页浏览窗口）、Browse（无参数浏览最近会话）。这使得 Agent 可以"记住"跨会话的上下文而不消耗当前窗口 token
3. **Memory 注入**：每轮对话开头，已保存的 persistent memory（user profile + 环境 facts + 经验笔记）自动注入 system prompt——与压缩不同，这些是高信号、经过筛选的持久化信息
4. **60 秒超时清理**：当工具调用超时或对话暂停超时，自动触发上下文清理以释放被闲置消耗的 token

**MemGPT/Letta 的虚拟内存方法**：

MemGPT（UC Berkeley，后更名为 Letta）引入了类似操作系统的虚拟内存概念：Agent 拥有一个"主上下文窗口"（类比 RAM）和"外部存储"（类比 Disk）。Agent 通过学习到的策略自主决定何时将信息从主上下文"换出"到外部存储（类似 page out），以及何时将需要的信息从外部存储"换入"到主上下文（类似 page in）。这种设计让 Agent 理论上可以处理无限长的对话——代价是每次换页时的决策延迟。

**Token 预算管理实战**：

一个 Agent 的单轮 LLM 调用需要为以下内容预留 token：

```
总预算 (如 200K tokens)
├── System Prompt     (~2-10K)  固定开销，工具描述是最大变量
├── Tools Schema      (~2-5K)   工具越多，schema 越占空间
├── Conversation      (动态)    对话历史 + 工具调用结果
├── Injected Memory   (~1-3K)   持久化记忆注入
└── Output Reserve    (~4-16K)  模型推理输出空间
```

关键设计决策：
- **工具 Schema 瘦身**：Hermes 的 toolsets 机制按需注册工具（而非全局加载），大幅减少 token 开销。例如 cronjob 工具集仅在需要调度任务时才注册
- **工具结果截断**：工具返回的超大结果（如 `read_file` 返回 500 行代码）在注入上下文前会被截断——保留头尾，丢弃中间——防止一次工具调用耗尽全部预算
- **System Prompt 缓存**：Anthropic/OpenAI 提供 prompt caching——固定前缀（system prompt + 前几轮对话）可被缓存，后续轮次仅发送增量，显著降低 token 消耗和延迟

### 10.8.2 工具调用编排与权限系统

Agent 的本质是 LLM + 工具循环。工具调用的编排质量直接影响 Agent 的可靠性和效率。

**工具 Schema 设计：隐含的 Prompt 工程**

工具对 LLM 的可见形式是一段 JSON Schema 描述——`name`、`description`、`parameters`。这段描述的质量决定了 LLM 选择该工具的准确率。核心原则：

1. **`description` 比 `name` 更重要**——LLM 根据语义匹配选择工具，模糊的 `description` 导致工具误用
2. **参数描述需要包含约束和示例**——`"path": "Absolute file path (e.g., /home/user/file.txt)"` 优于 `"path": "file path"`
3. **错误模式需在 description 中预告**——"Returns error if file does not exist" 让 LLM 提前准备错误处理策略

**工具选择机制**：

当 Agent 面对 20+ 个工具时，LLM 的选择准确率会下降——这被称为"工具爆炸"问题。三大 Agent 的应对策略：

| Agent | 工具数量 | 策略 | 实现方式 |
|-------|:------:|------|---------|
| **Claude Code** | ~20 预定义 | 精确限定 action space | 每个工具接口精确限定能力范围，不暴露底层灵活性 |
| **Hermes** | 30+（按需） | **Toolsets 分组** | 工具按功能分组成 toolsets（file/terminal/web/browser/delegation 等），按平台/场景选择性启用 |
| **OpenClaw** | 可变 | 装饰器注册 + 分组 | 工具通过装饰器注册，运行时按任务类型加载不同工具子集 |

Hermes 的 toolsets 机制是最精细的：工具在 `toolsets.py` 中定义为 `TOOLSETS` 字典，`_HERMES_CORE_TOOLS` 是大多数平台的默认工具集。用户可以按平台禁用工具集（如 Telegram 上禁用 terminal），并可按任务类型启用专用工具集（如 kanban 工具仅在多 agent 看板场景中加载）。

**并行工具调用**

当 Agent 需要同时获取多个独立信息时（如读取三个文件），并行执行可以大幅降低延迟。实现机制：

1. LLM 返回多个 `tool_calls` → Agent 分析依赖关系：
   - **无依赖** → 并行执行（同批次 dispatch）
   - **有依赖**（工具 B 需要工具 A 的输出）→ 串行执行
2. 依赖分析在 Agent harness 层完成，不需要 LLM 参与——LLM 只需声明需要哪些工具，harness 负责调度

Hermes 的 `delegate_task` 工具支持 `tasks` 数组模式——一次派发最多 3 个并行子任务（`delegation.max_concurrent_children`），每个子任务在独立上下文中运行。

**权限系统设计**

Agent 可以执行危险操作（删文件、改生产配置、发消息），权限系统是安全的基础：

| Agent | 权限模型 | 实现方式 |
|-------|---------|---------|
| **Claude Code** | 白名单 + 逐次确认 | 每次工具调用弹确认框，高风险操作（`rm -rf`、`git push --force`）需要二次确认门 |
| **Hermes** | 三级：manual/smart/off | `approvals.mode: manual`（默认，每次都确认）→ `smart`（辅助 LLM 评估风险，低风险自动批准）→ `off`（YOLO 模式） |
| **OpenClaw** | 信任模型 | 默认信任，依赖用户启动时确认；无运行时逐次确认机制 |

Hermes 的安全设计特别值得注意：
- **环境变量隔离**：MCP Stdio 子进程不继承 shell 环境变量——仅传递安全基线（`PATH`、`HOME` 等），防止 token/credential 意外泄露给第三方 MCP server
- **Secret 脱敏**：工具输出在注入上下文前扫描 credential 模式（`ghp_...`、`sk-...`、`token=` 等），自动替换为 `[REDACTED]`
- **PII 脱敏**：`privacy.redact_pii` 可选开关，Gateway 模式下 hash 用户 ID、去除电话号码

**错误恢复模式**

Agent 的工具调用可能因多种原因失败：超时、权限不足、参数格式错误、环境不可用。恢复策略是 Agent 可靠性的核心：

| 失败类型 | 恢复策略 | 实现 |
|---------|---------|------|
| **工具超时** | 重试 + 降低复杂度 | 第一次超时 → 重试（更简单的参数）；第二次超时 → 换替代工具 |
| **工具返回错误** | LLM 解读错误并调整 | 工具返回 `{"error": "file not found: /tmp/x"}` → LLM 分析错误 → 选择 `search_files` 找文件 → 重试 |
| **Agent 卡死** | 安全阀中断 | 连续 N 次相同工具调用失败 → 触发 stuck detection → 重置 Agent loop |
| **不可恢复** | 优雅降级 | 跳过该步骤，尝试用剩余能力完成任务 |

Claude Code 在错误恢复上的投入最多——有专门的 `Error Recovery` 层（执行层），自动检测失败模式并回退重试。Hermes 依赖 LLM 自身的错误解读能力 + 工具调用循环中的重试逻辑。

### 10.8.3 多 Agent 协作实现内幕

从单一 Agent 到多 Agent 协作，核心挑战不是"让更多 Agent 一起工作"，而是以下几个工程问题。

**通信拓扑与消息路由**

多 Agent 系统的通信拓扑决定了系统的可扩展性和容错能力：

```
┌──────────────────────────────────────────────────────┐
│  A. 层级式 (Orchestrator → Workers)                  │
│  ┌────────┐                                          │
│  │Orchstr.│──→ Worker1, Worker2, Worker3             │
│  └────────┘    单向委派 + 结果收集                    │
│  代表：Claude Code idle sub-agents、Hermes delegate  │
├──────────────────────────────────────────────────────┤
│  B. 对等式 (Peer-to-Peer)                            │
│  Agent1 ⇄ Agent2 ⇄ Agent3                           │
│  每个 Agent 独立通信，无中心节点                       │
│  代表：MetaGPT（角色间直接对话）                        │
├──────────────────────────────────────────────────────┤
│  C. 黑板式 (Blackboard)                              │
│  ┌──────────────────────┐                            │
│  │    Shared State DB   │                            │
│  └────┬─────┬─────┬─────┘                            │
│      A1    A2    A3                                  │
│  Agent 读写共享状态，不直接通信                         │
│  代表：Hermes Kanban (SQLite 黑板)                    │
└──────────────────────────────────────────────────────┘
```

**Hermes Kanban 系统——持久化多 Agent 协作**

Hermes 内置了一个完整的持久化多 Agent 协作系统（Kanban）：

- **持久化黑板**：基于 SQLite 的共享任务看板，非易失存储，进程崩溃后状态不丢失
- **Dispatcher（调度器）**：运行在 Gateway 内的调度进程，负责回收过期声明、提升就绪任务、原子分配任务给 worker profile
- **Worker 隔离**：每个 worker 是一个独立的 Hermes profile，拥有自己的配置、技能、记忆。Worker 通过 `HERMES_KANBAN_TASK` 环境变量接收任务上下文，使用受限的 `kanban_*` 工具集
- **故障处理**：任务超时后自动回收（claim 过期），达到 `failure_limit`（默认 2 次）后自动阻塞任务
- **Tenant 隔离**：Board 是硬边界，Tenant 是 Board 内的软命名空间

**Hermes delegate_task——轻量级子代理**

与 Kanban（持久化、跨进程）不同，`delegate_task` 是进程内的轻量级委托：

- **上下文隔离**：子代理运行在独立的对话上下文中，不继承父代理的对话历史——只接收 `goal` + `context` 参数
- **并行批处理**：`tasks` 数组模式可同时派发多个子任务（上限 `delegation.max_concurrent_children`，默认 3）
- **角色限制**：`leaf`（默认，不可再委托）vs `orchestrator`（可再委托，受 `max_spawn_depth` 限制）
- **非持久化**：子代理结果在父代理进程结束后丢失——适合快速并行子任务，不适合长时间自主任务

**Claude Code 子代理——后台持续优化**

Claude Code 的子代理机制与 Hermes 不同：
- 子代理在 Agent **空闲时自动触发**——不需要用户显式派发
- 用途是"维护"而非"执行任务"——自动读取文件、更新文档、补充缺失信息
- 子代理的工作方式是对 agent loop 的递归调用，共享同一套工具系统

**多 Agent 系统的实际挑战**

| 挑战 | 表现 | 缓解方案 |
|------|------|---------|
| **通信成本** | Agent 间对话随数量 O(n²) 增长，token 消耗激增 | 结构化消息（JSON）、摘要传递、层级拓扑减少直连 |
| **上下文污染** | 一个 Agent 的噪声和错误传递给其他 Agent，级联放大 | 消息过滤、置信度标注、独立上下文 + 显式信息传递 |
| **共识分歧** | 多个 Agent 对同一问题给出冲突答案 | 投票、辩论（Agent 间互审）、仲裁（上层 Agent 裁决） |
| **资源竞争** | 多个 Agent 同时修改同一文件/资源 | 文件锁、Git worktree 隔离（`hermes -w`）、看板任务分配 |
| **观测性** | 多 Agent 系统的调试远难於单 Agent——需追踪消息流、状态变更、故障源 | 结构化日志、trace ID 贯穿、Kanban 的 runs/log 审计 |

### 10.8.4 三大 Agent 技术实现深度对比

下表将 Claude Code、Hermes Agent、OpenClaw 三者的核心技术维度并排比较——聚焦"under the hood"而非产品功能：

| 技术维度 | Claude Code | Hermes Agent | OpenClaw |
|---------|-------------|-------------|----------|
| **Agent Loop** | 五层 harness，固定架构 | 单层 while，极简设计 | 模块化可替换（Planner/Executor/Memory） |
| **上下文管理** | 三層记忆 + 自适应窗口 + idle 自更新 | 压缩触发（50% 阈值，20% 目标比）+ FTS5 会话搜索 + Memory 注入 | 可插拔 memory 后端（文件/向量库），静态窗口 |
| **Token 预算** | 弹确认消耗 token，需人工授权 | toolsets 按需注册（30+ 工具集可选），最小化 schema 开销 | 装饰器注册，工具分组 |
| **工具编排** | ~20 预定义工具，精确 action space | toolsets 分组 + 并行执行 + MCP 原生支持 | 装饰器注册 + 并行/串行调度 |
| **权限模型** | 白名单 + 逐次确认 + 二次确认门 | manual/smart/off 三级 + 环境变量隔离 + secret/PII 脱敏 | 信任模型，无运行时确认 |
| **错误恢复** | 专用恢复层：检测失败 → 自动回退重试 | LLM 错误解读 + 工具循环重试 + 超时回退 | 基本重试逻辑 |
| **子代理** | 后台 idle 子代理（自动维护文档） | delegate_task（leaf/orchestrator）+ Kanban（持久化多 Agent） | 模块化委托 |
| **记忆系统** | Inline → memory.md 指针 → 文件持久化 | Memory 工具（持久化注入）+ FTS5 全文搜索 + 可插拔后端 | 文件存储 + 可插拔后端 |
| **跨会话学习** | 项目级 context 适应（CLAUDE.md 等） | ⭐ 自动 skill 创建/优化 + curator 生命周期管理 | 无自动学习 |
| **MCP 集成** | 原生深度集成（所有工具基于 MCP 架构） | 原生 MCP client（stdio/HTTP 双 transport，断线重连，安全隔离） | 兼容 MCP |
| **安全模型** | 五层安全 harness + 每次确认 | 环境隔离 + 脱敏 + 提示注入扫描（context files） | 基本 |

**选型指南**：

| 场景 | 推荐 | 理由 |
|------|------|------|
| 需要最高安全性和可靠性 | Claude Code | 安全 harness 最成熟，错误恢复最完善 |
| 需要跨会话持续进化 | Hermes Agent | 唯一具备 Learning Loop + 自动 skill 创建的系统 |
| 需要多平台部署 | Hermes Agent | 原生支持 20+ 通讯平台，单 agent 核心多表面 |
| 研究/实验 Agent 架构 | OpenClaw | 模块化设计允许独立测试不同组件组合 |
| 企业多 Agent 工作流 | Hermes Agent | Kanban + delegate_task + cronjob 提供完整协作基础设施 |
| 大厂第一方工具链整合 | Claude Code | Anthropic 模型原生优化 + MCP 生态最深 |

---

## 10.9 Agent 训练方法 🔥

Agent 能力的获取已从"靠更大的基座模型 + 更精巧的 prompt"转向**专门的 Agent RL 训练**。2025-2026 年，学术界和工业界在这条路径上取得了实质性突破。

### 10.9.1 为什么 Agent 需要专门训练？

SFT 教模型"按格式回答"，但 Agent 需要的能力远超格式跟随：

| 能力 | SFT 能教吗？ | 为什么需要 RL？ |
|------|:----------:|-----------------|
| **多步规划** | 部分（给例子） | RL 可以通过探索学习到比示例更优的规划策略 |
| **错误恢复** | 难以教 | SFT 数据通常是"成功路径"，RL 可以从失败中学习 |
| **工具选择** | 可以教基础 | RL 优化端到端成功率，自动发现更优的工具使用模式 |
| **长时域执行** | 不能 | 50 步以上的任务，中间奖励信号必不可少 |
| **自我纠错** | 可以教 | RL 的试错机制天然适合纠错学习 |

### 10.9.2 terminal-bench-rl：终端 Agent 的 GRPO 训练

[terminal-bench-rl](https://github.com/Danau5tin/terminal-bench-rl) 是首个将 GRPO 大规模应用于终端 Agent 训练的完整 pipeline。

**核心设计**（Stanford Terminal-Bench #1）：

1. **环境**：89 个真实终端任务（系统管理、文件操作、脚本编写等）
2. **奖励**：65% 答案验证（exact match / pass@k）+ 35% LLM-as-Judge（评估过程质量）
3. **训练**：GRPO 扩展到 32×H100 跨 4 节点，基于 Qwen3 基座
4. **结果**：**Terminal-Agent-Qwen3-32b** 在 TerminalBench 上取得 Qwen3 类模型最高分

**关键洞察**：纯 SFT 的训练数据无法覆盖终端任务的多样性（command 组合爆炸），RL 的探索机制天然适合这个场景。GRPO 的无 critic 设计降低了训练复杂度。

（参考：terminal-bench-rl GitHub, ⭐392）

### 10.9.3 verl-agent：字节跳动的 Agent RL 框架

[verl-agent](https://github.com/langfengQ/verl-agent) 是 veRL 的 Agent 扩展（⭐1,991, NeurIPS 2025），国内团队的最佳起点。

**核心算法**：

| 算法 | 发表 | 核心贡献 |
|------|------|---------|
| **GiGPO** | NeurIPS 2025 | Group-in-Group PPO：组内+组间双层 Advantage 估计 |
| **GraphGPO** | ICML 2026 | 图结构 PPO：对 agent 轨迹构建 DAG，结构化 credit assignment |
| **HGPO** | ICLR 2026 | 分层 PPO：高层规划 + 低层执行的层次化 RL |

**关键特性**：
- 支持**多步 rollout**（step-independent），可扩展到 50+ 步 agent 任务
- 支持**视觉 + 文本** agent 环境
- 配套模型和训练数据在 HF 上开源
- 已有大厂采用：阿里 ROLL、OpenManus-RL

> 对于国内团队，verl-agent 是目前最成熟的 Agent RL 训练方案——不需要从零搭建 pipeline。

### 10.9.4 AHE：不训练模型，训练 Harness

Agentic Harness Engineering（AHE, ⭐542）提出了一条**完全不同的路径**：固定基座模型，自动进化包围模型的 harness 组件。

**三层可观测性**：
1. **Component Observability**：将 harness 分解为 7 个正交组件（系统提示词、工具描述、中间件、skills 等），每个组件 git 版本管理
2. **Experience Observability**：10M token 的原始轨迹 → 分层报告，优化器可钻取到任何 rollout
3. **Decision Observability**：提出有证据支持的编辑，预测影响，下一轮自动证伪错误决策

**效果**：10 轮迭代后，Terminal-Bench 2 pass@1 从 **69.7% → 77.0%**（GPT-5.4）。超出了手写 Codex（71.9%）和 ACE/TF-GRPO 基线。

> AHE 的洞见：**RL 优化的是模型，AHE 优化的是包围模型的壳。** 两者可以叠加——先用 AHE 找到最优 harness 配置，再对配置下的模型做 RL。

### 10.9.5 训练路径选择

| 场景 | 推荐方案 | 理由 |
|------|---------|------|
| 终端/Shell Agent | terminal-bench-rl (GRPO) | Stanford 验证，代码全开源 |
| 通用 Agent RL | verl-agent (GiGPO) | 字节跳动，国内无障碍，学术验证充分 |
| 资源有限 | AHE（不训练模型） | 只需 API 调用，无需 GPU 集群 |
| SWE-bench 代码 Agent | mini-swe-agent + SWE-smith | Princeton/Stanford，专门为 FT/RL 研究设计 |

### 10.9.6 SWE-RL：软件演化数据驱动的 Agent RL

[SWE-RL](https://arxiv.org/abs/2502.18449)（Meta/ByteDance, 2025.02）提出了一个核心洞察：**开源软件的演化历史本身就是天然的 Agent RL 训练数据**。

方法：从真实 GitHub 仓库中挖掘 bug-fix pairs——buggy code 作为 state，correct fix 作为 target action——模型学习「从问题状态推理到正确修复」的完整过程，而非简单的 pattern matching。

| 发现 | 细节 |
|------|------|
| 数据规模化 | 从 GitHub 自动挖掘，无需人工标注，可构建百万级训练样本 |
| 上下文关键性 | 仅给 diff 不足以学会修复，必须提供完整 repo structure 作为上下文 |
| 效果 | RL 训练的模型比纯 SFT 模型在 SWE-bench Verified 上修复率提升 10-15% |

> SWE-RL 的启示：Agent 训练数据不一定需要人工构造——真实世界的软件演化就是最好的「专家演示」。

### 10.9.7 其他重要 Agent RL 方法

除了 terminal-bench-rl 和 verl-agent 两条主线，2025 年还涌现了多项关键技术：

**DeepSWE：Online RL on SWE-bench（2025.04）**
让模型**实时**与代码仓库交互并接收反馈——不同于 offline RL 从固定数据集学习。online RL 的探索机制使模型可以主动尝试不同的修复路径并从失败中恢复，在 SWE-bench Verified 上达到 ~45%（中等规模模型）。核心发现：online RL 显著优于 offline——因为模型可以在训练中主动探索 fail→recover 的完整路径。

**DAPO：Dynamic sAmpling Policy Optimization（清华/字节, 2025.03）**
针对 agent 场景中 reward sparsity 问题设计：(a) 当 agent 在某个 task 上持续失败时，自动提高采样温度增加探索性；(b) 引入 hindsight experience replay——将失败的 trajectory 重新标注为正确路径的一部分。在多个 agent benchmark 上（coding、web navigation）取得一致提升。

**AgentRx：Execution Feedback 嵌入 RL Loop（2025.06）**
核心创新是将 execution sandbox 直接嵌入 RL training loop——模型生成代码 → 沙箱执行 → 获取 stdout/stderr + exit code 作为 reward 信号。这是客观且 scalable 的 reward：结合 test-passing reward + code-quality reward（linting、formatting）的多目标 RL，防止模型产生「通过测试但代码质量差」的 reward hacking。仅需 ~1000 条训练任务即可产生显著改进。

### 10.9.8 Agentless 的启示：训练模型还是训练框架？

[Agentless](https://arxiv.org/abs/2407.01489)（UIUC/CMU, 2024.07）用一个反直觉实验影响了整个 Agent RL 方向：

> **仅使用简单的两阶段流程（localization + patching），不依赖任何 agent scaffold，在 SWE-bench Lite 上达到 27.33%。** 这个成绩超越了当时许多复杂的 agent 系统。

核心启示：
1. **强模型 + 简单 pipeline > 复杂 agent + 弱模型**——模型原生能力是上限
2. 这直接催生了「RL 训练模型本身而非优化 agent harness」的思路
3. 2025 年下半年共识：**RL 训练 + harness 优化不是二选一，而是叠加——RL 提升模型上限，harness 确保下限**

---

## 10.10 前沿应用与趋势

掌握了 Agent 的架构、内幕技术和训练方法后，最后来看 2025-2026 年 Agent 技术的产业化进展和核心辩论。

### 10.10.1 自主编程 Agent 的军备竞赛

SWE-bench Verified 已成为 Agent 编程能力的"奥运会"。它的演进史本身就是 Agent 技术发展的缩影：

| 时间 | 系统/模型 | SWE-bench Verified | 关键方法 |
|------|----------|:------------------:|---------|
| 2024.03 | Devin 1.0 | ~13.86% | 首个端到端 coding agent |
| 2024.05 | SWE-agent + GPT-4o | ~20% | ACI (Agent-Computer Interface) 设计 |
| 2024.11 | Claude 3.5 + 改进 scaffold | ~33% | 强模型 + 自定义 harness |
| 2024.12 | Agentless | ~27% | 简单两阶段 pipeline，去 agent 化 |
| 2025.02 | Claude 3.7 Sonnet 原生 | ~50% | 模型原生能力跃升 |
| 2025.04 | Devin 2.0 | ~50%+ | Hierarchical planning + visual understanding |
| 2025.06 | Factory AI / CodeGen | ~60% | 专用 coding agent 创业公司，自研模型 |
| 2026 Q1 | multi-agent + voting | **>80%** | 多 agent 投票 + 验证循环 + o4 推理 |

**关键参与者的技术路线**：

- **SWE-agent + ACI（Princeton）**：证明了「好的 interface 设计」本身就能大幅提升 agent 表现——即使模型不是最强。ACI 的核心原则：简洁命令格式、只展示相关文件上下文、linter/compiler 反馈直接嵌入 agent 视图。

- **Factory AI**（创业公司，2025.06 公布成绩）：自研 coding-specialized 模型而非通用 LLM；引入「code understanding graph」对代码库建图来理解跨文件依赖；test generation + self-repair loop（自动生成测试 → 运行 → 根据结果自我修复）。

- **OpenAI Codex CLI + o3**（2025.03-06）：开源终端 coding agent（Apache 2.0），结合 o3 推理模型的 chain-of-thought + test-time compute scaling，在复杂 bug 修复上显著超越传统模型，支持 sandbox execution。

> ⚠️ SWE-MERA 报告指出 SWE-bench Verified 已有约 33% 的数据污染率，SOTA 得分含水分。详见 §10.10。

### 10.10.2 多 Agent 协作系统

2025-2026 年，从"一个 super-agent 做所有事"转向**专业化多 agent 协作**。核心框架包括：

| 框架 | 开发者 | 2025 年进展 | 核心特点 |
|------|--------|-----------|---------|
| **MetaGPT v2** | 学术界 | 加入 SOP 规范化 + RAG code gen | 模拟软件公司：PM→Architect→Engineer→QA |
| **AutoGen v0.5** | Microsoft | Magentic-One 通用系统 | 5 个 agent（Orchestrator + WebSurfer + FileSurfer + Coder + Terminal） |
| **ChatDev** | 学术界 | 支持瀑布/敏捷多流程 | 自然语言对话驱动的多 agent 协作 |
| **CrewAI v1.0** | 社区 | conditional routing + inter-agent memory | 基于角色的 Agent→Task→Crew 层次 |
| **LangGraph** | LangChain | 2025 最流行选择之一 | 有向图定义 agent 工作流，支持循环/检查点/human interrupt |

多 agent 系统的核心挑战：
1. **通信开销**：agent 间对话随数量平方增长，需设计高效的通信协议
2. **共识机制**：多个 agent 对同一问题产生分歧时——投票、辩论、还是仲裁？
3. **任务分解**：如何自动将复杂任务拆分为适合独立 agent 的子任务
4. **故障隔离**：一个 agent 的失败不应级联影响整个系统

### 10.10.3 计算机使用 Agent（Computer Use）

2025 年是"Computer Use Agent"元年，两大主要玩家：

**Claude Computer Use（Anthropic, 2024.10→2025.05 正式版）**：
首个商用 CUA API——发送截图给模型，模型返回鼠标/键盘操作指令。使用专门的视觉训练数据（大量截图 + 对应操作 pairs），在 OSWorld 上保持领先（正式版 ~30%+）。2025.05 更新支持更精细的鼠标控制（拖动、右键菜单）。促使 OpenAI 加速推出 Operator。

**OpenAI Operator（2025.01）**：
基于 GPT-4o 视觉能力 + 专门 CUA 训练，能自主操作浏览器完成任务（订餐、购物、填表、订票等）。采用「observe → plan → act」循环，使用 accessibility tree + screenshot 双模态感知网页状态。安全设计：敏感操作（支付、登录）需要用户接管（takeover mode）。

**基准 OSWorld（NeurIPS 2024）**：
369 个真实 OS 操作任务（安装软件、配置系统、编辑文档、处理邮件等），在 Ubuntu/Windows/macOS 虚拟机中运行。2025 年初最好模型成功率也仅 ~20-30%——说明真实计算机操作仍是 Agent 的巨大挑战。

技术栈：`视觉理解 (截图/VNC) → 动作生成 (点击/输入/滚动) → 状态验证 → 循环`

最大挑战是**跨应用泛化**——在一个 UI 上学到的操作模式难以迁移到另一个 UI。

### 10.10.4 长期自主执行

Agent 正在从"几分钟"向"数小时甚至数天"自主执行演进：

- **OpenAI Deep Research**（2025.02）：搜索数十到数百个网页、阅读 PDF、分析数据、生成带引用的研究报告，单次 5-30 分钟。使用专门 o3 推理模型作为后端。

- **MemGPT / Letta**（UC Berkeley, 2023-2025）：引入虚拟内存管理——agent 自主决定哪些信息保留在主上下文、哪些存档到外部存储。2025 年发布 Letta Cloud 商业产品。核心创新：让 agent 像操作系统一样管理自己的上下文内存。

- **AutoGuide**：从历史成功经验中自动提取「agent 指南」。对失败的任务 case 进行反思，提炼总结成未来类似任务的指导原则。

长期执行的核心技术：
1. **上下文压缩**：自动摘要历史，保持关键记忆（MemGPT 的虚拟内存管理是代表方案）
2. **检查点机制**：保存中间状态，支持断点续跑和错误恢复
3. **资源管理**：限制 token 预算、工具调用次数和 wall-clock 时间
4. **错误累积防御**：长时间运行中 agent 容易逐渐偏离正轨，需定期重新锚定原始目标

### 10.10.5 产品化浪潮：2025 年的关键产品

2025 年是 Agent 从 research demo 变成 real product 的转折年。本节聚焦几个里程碑产品。

**Manus（Monica.im, 2025.01-03）**：
中国首个引起全球关注的通用型 AI Agent 产品。与传统 chatbot 不同，Manus 能自主完成复杂多步任务——从「订机票酒店 + 做旅行攻略」到「分析股票 + 生成投资报告」到「爬取数据 + 写研究论文」。技术架构：(a) 多模型调度（Claude + GPT + 自研），根据任务类型选择最合适的后端；(b) 内置 browser + code executor + file system 三大工具；(c) todo list + plan-execute-review 任务管理范式；(d) 云端异步执行——用户提交任务后可关闭浏览器，完成后通知。Manus 引发的「harness vs model capability」争论是 2025 年最重要的技术辩论之一（详见 §10.10）。

**Devin（Cognition AI, 2024.03→2025.04）**：
2025 年最大的更新是 Devin 2.0——全面重构 agent architecture：(a) 引入 hierarchical planning（高层 plan + 低层 action executor）；(b) 新增 visual understanding（能看 UI 截图）；(c) 支持 multi-repo 跨仓库任务；(d) IDE 集成（VS Code 插件）+ Slack integration。SWE-bench Verified 达到 ~50%+。从 $500/月/席位 的定价引发的「agent 是否值得这个价格」讨论，到 2025 年企业用户增长验证了需求。

**Claude Code（Anthropic, 2025.02→2025.04 GA）**：
具体架构已在 §10.4 详述。产品层面的里程碑意义：第一家模型厂商亲自下场做 agent 产品，对 Cursor、Copilot 等第三方工具形成直接竞争。其 MCP 协议深度集成推动了 MCP 在行业中的广泛采用。

**Google ADK（2025.04 Google Cloud Next）**：
Google 的 Agent 开发框架，与 Gemini 模型生态深度集成：(a) 基于 A2A 协议——允许多个 agent 间通信和协作（详见 §10.10）；(b) 内置 Google Search/Maps/Calendar/Gmail 等生态工具；(c) Vertex AI Agent Builder 可视化构建；(d) 开源（Apache 2.0）。

### 10.10.6 Harness vs Model Capability：2025 年的核心辩论

这是 2025 年 AI Agent 领域最重要的一场辩论——Agent 的能力到底来自哪里？

**Harness 派（架构驱动）**：
代表：Manus、LangChain 社区、多 agent 框架（CrewAI、AutoGen）支持者。

核心论点：精巧的 agent 编排（planning、task decomposition、tool orchestration、memory management）是 agent 成功的关键，甚至可以使用较弱的模型 + 好的 harness 取得不错效果。

证据：(a) Manus 使用第三方模型 API 实现了令人印象深刻的任务自主性；(b) SWE-agent 的 ACI 设计使 GPT-4o 超越原生能力；(c) AHE 在不改动模型的情况下仅通过 harness 优化将 Terminal-Bench 2 从 69.7% 提升到 77.0%。

**Model 派（模型驱动）**：
代表：Anthropic（Claude Code 强调模型原生能力）、OpenAI（o3 推理突破）、Agentless 作者。

核心论点：模型能力是上限，好的 harness 只是锦上添花——强模型 + 简单 harness > 复杂 harness + 弱模型。

证据：(a) Agentless 证明简单 pipeline 就能接近复杂 agent 系统；(b) Claude 3.7 Sonnet 的原生 SWE-bench 能力远超需要精细调优 harness 的旧系统；(c) o3 推理模型配合简单 Codex CLI 就能达到 SOTA。

**趋同的共识（2025 年中）**：
1. **模型能力是上限，harness 是实现路径**——最强模型 + 好的 harness 是最终方案
2. **RL 训练结合了二者**——通过 agent-environment interaction 来提升模型原生能力，同时隐式学习了 harness 的逻辑
3. **不同任务需要不同平衡**——简单定义清晰的任务（如 bug fix），模型能力主导；复杂模糊的开放任务（如「帮我做一个电商网站」），harness 更重要
4. **端到端 RL 是融合之路**——2025 下半年的趋势是使用 RL 训练模型本身来承担更多 harness 的角色

### 10.10.7 MCP 协议的行业采用

MCP（Model Context Protocol）由 Anthropic 在 2024.11 开源，定位为 Agent-to-Tool 通信标准（协议细节已在 §10.7 详述）。

2025 年 MCP 经历了爆发式增长：
- **模型厂商**：Anthropic 原生支持 → OpenAI（2025.04 ChatGPT 支持 MCP）→ Google（ADK 兼容 MCP）
- **工具/平台**：Cursor、Windsurf、Sourcegraph Cody、Continue.dev 等 AI coding 工具集体支持
- **MCP Server 生态**：2025 年中已有 **2000+** 社区维护的 MCP Server，覆盖数据库、GitHub API、文件系统、浏览器等
- **企业采用**：2025 Q2 起金融、医疗、法律企业开始将 MCP 部署为内部 agent 架构标准

竞争对手：OpenAI 的 Function Calling / GPT Actions 仍是 MCP 的主要竞争对手，但 MCP 的开源和跨模型特性使其在开发者社区中更受欢迎。

### 10.10.8 评估污染与基准危机

2025 年初爆发了一场影响深远的信任危机：**SWE-bench 等主流 agent benchmark 存在严重的数据污染问题**。

**问题的根源**：
SWE-bench 的测试用例来自开源 GitHub 仓库的 issue+PR pairs，这些数据在 Internet 上公开可用。大型模型的预训练数据（Common Crawl）几乎肯定包含了这些 GitHub 数据。引发核心质疑：「模型是否真正学会了 coding agent 能力，还是仅仅记忆了 correct fix？」

**缓解措施**：

| 措施 | 说明 |
|------|------|
| SWE-bench Verified | 移除可能在预训练数据中出现的实例，保留 500 个高质量子集 |
| SWE-bench Multimodal | 加入需要视觉理解的新任务，降低纯文本记忆可能性 |
| Hidden test sets | 定期发布不公开的新测试集 |
| 动态任务生成 | 每次测试时自动生成新的任务变体 |

**行业影响**：
- 「benchmark SOTA」的含金量下降，社区越来越重视「生产环境实际表现」而非 benchmark 得分
- **Evaluation-as-a-Service** 兴起：Scale AI、Braintrust、LangSmith 提供 private evaluation dataset；Meta 的 GAIA 2.0 计划发布完全非公开的 benchmark
- SWE-MERA 报告指出 SWE-bench Verified 已有约 33% 的数据污染率——这意味着目前所有声称的 SOTA 分数都需要打折看待

### 10.10.9 A2A 协议与 Agent 通信标准

Google 在 2025.04（Cloud Next '25）发布了 **A2A（Agent-to-Agent）协议**——与 Anthropic MCP 形成互补而非竞争的关系：

```
MCP：Agent ↔ Tool 通信    （agent 如何调用外部工具/数据源）
A2A：Agent ↔ Agent 通信   （多个 agent 之间如何协作）
```

A2A 的核心设计：
- 基于 HTTP/gRPC + JSON，使用 Agent Card（agent 能力声明文件，类似 OpenAPI spec）
- 支持任务发现——一个 agent 可以查询另一个 agent 的能力并委派任务
- 支持流式传输任务进度和多模态内容（文本、图片、音频）

2025 年的协议格局是三足鼎立：

| 协议 | 发布方 | 定位 | 状态 |
|------|--------|------|------|
| **MCP** | Anthropic | Agent-Tool | 生态最大（2000+ Server），跨模型支持 |
| **A2A** | Google | Agent-Agent | 刚起步，Google 生态绑定 |
| **OpenAI Actions** | OpenAI | Agent-Tool | GPT 生态内使用，闭源 |
| **ACP** | 开源社区 | 通用协议 | 试图统一上述标准的倡议，尚早期 |

预计还需要 1-2 年才能收敛到 1-2 个主流标准。胜利策略：谁能提供最好的开发者体验 + 最广泛的模型支持，谁就赢。

### 10.10.10 关键趋势总结

| 趋势 | 现状 | 影响 |
|------|------|------|
| **RL 训练 Agent** | 2025 年爆发，2026 年成为标配 | 从「prompt 工程」到「训练工程」的范式转换 |
| **Harness vs Model** | 共识趋同：RL 训练是融合之路 | 小团队优先优化 harness + AHE，大厂模型+harness 双修 |
| **MCP/A2A 协议** | MCP 领先，A2A 补充 | 工具互操作标准化，降低 agent 开发门槛 |
| **评测危机** | SWE-bench Verified ~33% 污染 | 需关注 SWE-MERA/Terminal-Bench 2.0/动态基准 |
| **产品化加速** | Claude Code / Devin / Manus / Operator | Agent 从 research demo 变成 real product |
| **端到端 Agent 模型** | RL 训练的 agent-native 模型兴起 | 未来可能不需要外部 harness，模型即 agent |

---

## 参考来源

- [Dive into Claude Code: The Design Space of Today's and Future AI Agent Systems](https://arxiv.org/abs/2604.14228) — VILA-Lab, 2026. [Used for: §10.4]
- [Hermes Agent Documentation](https://hermes-agent.nousresearch.com/docs/) — Nous Research. [Used for: §10.5, §10.7, §10.8]
- [Model Context Protocol Specification](https://modelcontextprotocol.io) — Anthropic. [Used for: §10.7]
- [SWE-bench: Can Language Models Resolve Real-world GitHub Issues?](https://arxiv.org/abs/2310.06770) — Jimenez et al., ICLR 2024. [Used for: §10.3]
- [Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in the Terminal](https://arxiv.org/abs/2601.11868) — 2025. [Used for: §10.3]
- [GAIA: A General AI Assistant Benchmark](https://arxiv.org/abs/2311.12983) — Mialon et al., 2023. [Used for: §10.3]
- [WebArena: A Realistic Web Environment for Building Autonomous Agents](https://arxiv.org/abs/2307.13854) — Zhou et al., ICLR 2024. [Used for: §10.3]
- [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](https://arxiv.org/abs/2404.07972) — Xie et al., NeurIPS 2024. [Used for: §10.3]
- [How We Broke Top AI Agent Benchmarks: And What Comes Next](https://moogician.github.io/blog/2026/trustworthy-benchmarks-cont/) — 2026. [Used for: §10.3]
- [The Claude Code Leak: 10 Agentic AI Harness Patterns](https://kenhuangus.substack.com/p/the-claude-code-leak-10-agentic-ai) — Ken Huang, 2026. [Used for: §10.4]
- [SWE-bench Leaderboard](https://www.swebench.com/) — SWE-bench Team. [Used for: §10.3]
- [SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Software Evolution](https://arxiv.org/abs/2502.18449) — Meta/ByteDance, 2025.02. [Used for: §10.9]
- [Agentless: Demystifying LLM-based Software Engineering Agents](https://arxiv.org/abs/2407.01489) — UIUC/CMU, 2024.07. [Used for: §10.9]
- [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793) — Princeton, 2024.05. [Used for: §10.10]
- [A2A Protocol Specification](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/) — Google, 2025.04. [Used for: §10.10]
- [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560) — UC Berkeley, 2023-2025. [Used for: §10.8]
- [Hermes Agent Native MCP Client Reference](https://hermes-agent.nousresearch.com/docs/) — Nous Research. [Used for: §10.7, §10.8]
