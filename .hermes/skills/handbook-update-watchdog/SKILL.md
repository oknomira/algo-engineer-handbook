---
name: handbook-update-watchdog
description: "Periodic update workflow for the algo-engineer-handbook. Check for outdated content, latest papers, and new methods in each chapter."
version: 2.0.0
metadata:
  hermes:
    tags: [handbook, maintenance, update, research]
    related_skills: [handbook-content-filler]
---

# Handbook Update Watchdog

Maintenance workflow for keeping the [algo-engineer-handbook](https://github.com/changshivek/algo-engineer-handbook) current.

## Project Info

- **Local path**: `/home/changshivek/.hermes/algo-engineer-handbook`
- **Remote**: `https://changshivek:TOKEN@github.com/changshivek/algo-engineer-handbook.git`
- **Build**: `honkit build` → `_book/` → gh-pages branch
- **Pages URL**: `https://changshivek.github.io/algo-engineer-handbook/`

## Watchdog Tasks

### 1. New Paper Check (Per Chapter)

For each chapter, periodically check arxiv for:
- New papers that supersede cited references
- New methods not yet covered
- Errata or corrections to cited papers

Priority order (highest first):
- 07-RL: new alignment methods after GRPO/OPD
- 10-Agent: new agent benchmarks, Claude Code updates
- 09-推理: new speculative decoding methods
- 04-CPT: new data mixing strategies
- 03-Pretrain: new scaling law findings

### 2. Outdated Content Flag

When a new paper contradicts content:
1. Mark the affected section with `> ⚠️ 待更新: [reason]`
2. Note the new paper reference
3. Prepare a PR with updated content

### 3. Tech Report Updates

Check major model families for new tech reports:
- DeepSeek series (V5, etc.)
- LLaMA series
- Qwen series
- Gemma series
- Claude (when they publish technical details)

### 4. GitHub Pages Health

- Verify gh-pages branch exists and has recent build
- Verify book.json plugins are correctly configured
- Check for broken links in the site

## Update Flow

1. `git checkout -b update/<topic>`
2. Search arxiv for latest papers (use proxy: HTTPS_PROXY=http://127.0.0.1:37890)
3. Update chapter content + references
4. Run KaTeX check (see handbook-content-filler skill)
5. Commit: `git commit -m "🔄 Update <chapter>: <summary>"`
6. Push, merge, rebuild gh-pages

## Cron Job Template

For automated weekly checks:
```bash
# Check for new arxiv papers in key areas
# Topics to check separated by searches:
HTTPS_PROXY=http://127.0.0.1:37890 curl -s "https://arxiv.org/search/?query=LLM+alignment+new+method+2025&searchtype=all"
```
