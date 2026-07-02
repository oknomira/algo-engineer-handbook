# 算法工程师知识技能手册

> 从数学基础到 Agent 的全栈知识体系 — 一本面向算法工程师的日常使用与速查手册

## 关于本书

本书系统性地覆盖算法工程师所需的核心知识体系，涵盖：
- **基础理论**：数学基础、大模型结构与原理
- **训练全链路**：Pre-train → Continue Pre-train → PEFT → SFT → RL
- **工程实践**：大规模分布式训练、推理优化、常用框架指南
- **前沿拓展**：Agent 与大模型应用

### 内容原则

- **严谨正确**：关键算法引用原始论文，多源互证
- **工程导向**：兼顾原理深度与落地实践
- **持续更新**：配套自动化内容维护机制，追踪领域前沿

## 快速导航

| 章节 | 内容 |
|------|------|
| [01-数学基础](./docs/01-数学基础/README.md) | 线性代数、概率论、信息论、优化 |
| [02-大模型基础结构](./docs/02-大模型基础结构/README.md) | Transformer、Attention、位置编码 |
| [03-Pretrain](./docs/03-Pretrain/README.md) | 预训练策略与数据 |
| [04-Continue-Pretrain](./docs/04-Continue-Pretrain/README.md) | 持续预训练 |
| [05-PEFT](./docs/05-PEFT/README.md) | 参数高效微调 |
| [06-SFT](./docs/06-SFT/README.md) | 监督微调 |
| [07-RL](./docs/07-RL/README.md) | 强化学习与对齐 |
| [08-分布式训练](./docs/08-分布式训练/README.md) | 大规模分布式训练 |
| [09-推理](./docs/09-推理/README.md) | 推理优化与部署 |
| [10-Agent](./docs/10-Agent/README.md) | Agent 与大模型应用 |
| [11-常用算法细讲](./docs/11-常用算法细讲/README.md) | 算法深度解析 |
| [12-框架指南](./docs/12-框架指南/README.md) | 常用框架对比与指南 |
| [13-参考文献](./docs/13-参考文献/README.md) | 论文与延伸阅读 |

## 使用方式

### 在线阅读
本书通过 GitHub Pages 部署，支持全文搜索。
> 注：GitHub 账号暂被限制，Pages 无法公开展示。账号解封后自动恢复访问。
> 本地构建的命令为 `honkit build`，输出在 `_book/` 目录。

### 本地阅读
```bash
git clone https://github.com/changshivek/algo-engineer-handbook.git
cd algo-engineer-handbook
# 使用你喜欢的 Markdown 阅读器打开
```

## 贡献与更新

本书内容由自动化流程辅助维护。如发现问题或希望贡献，欢迎提交 Issue 或 PR。

## License

MIT
