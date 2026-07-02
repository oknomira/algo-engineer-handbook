---
name: handbook-content-filler
description: "Fill chapters of the algo-engineer-handbook GitBook project. Structured pipeline: outline → research → write → KaTeX check → commit → build → gh-pages."
version: 2.0.0
metadata:
  hermes:
    tags: [handbook, content, writing, research, citation]
    related_skills: [handbook-update-watchdog]
---

# Handbook Content Filler (Project)

Project-specific skill for writing chapters of the [algo-engineer-handbook](https://github.com/changshivek/algo-engineer-handbook).

## Project Info

- **Local path**: `/home/changshivek/.hermes/algo-engineer-handbook`
- **Remote**: `https://changshivek:TOKEN@github.com/changshivek/algo-engineer-handbook.git`
- **Build**: `honkit build` → output to `_book/`
- **Deploy**: `gh-pages` branch (legacy mode), manual rebuild after each merge
- **Pages URL**: `https://changshivek.github.io/algo-engineer-handbook/`
- **Structure**: GitBook format, Chinese + English terms, KaTeX math
- **Reference banks**: None in-repo; references are tracked per-chapter in each file's "参考来源" section

## Workflow

### Phase 1: Load Skill & Branch

1. `cd /home/changshivek/.hermes/algo-engineer-handbook`
2. Load this skill: `skill_view(name='handbook-content-filler')`
3. `git checkout master && git pull`
4. Create branch: `git checkout -b content/<chapter-name>`

### Phase 2: Research & Outline

5. Search web for key papers (arxiv), official docs, and implementation references
6. Compile structured outline with key references per sub-section
7. Mandatory: present outline to user and wait for approval before writing

### Phase 3: Write Content

8. Write at 8-15K chars per chapter, Chinese narrative with English terms
9. Every method must include limitations and failure modes
10. Record sources in "参考来源" at chapter bottom

### Phase 4: KaTeX Check

11. Run the check script before every commit:
```bash
cd /home/changshivek/.hermes/algo-engineer-handbook && python3 -c "
import re
with open('docs/<chapter>/README.md') as f: t=f.read()
e=[]
for i,l in enumerate(t.split(chr(10)),1):
 for m in re.findall(r'\\\\text\{([^}]*)\}',l):
  if '_' in m: e.append(f'[{i}] \\text with underscore: {m}')
for m in re.finditer(r'\$\$(.*?)\$\$',t,re.DOTALL):
 b=m.group(1)
 if '<' in b and '\\\\lt' not in b: e.append('< in display math')
for m in re.findall(r'(?<!\$)\$([^$\n]+?)\$',t):
 if '<' in m and '\\\\lt' not in m: e.append(f'< in inline math: \${m}\$')
for i,b in enumerate(re.findall(r'\$\$(.*?)\$\$',t,re.DOTALL)):
 o=b.count('{'); c=b.count('}')
 if o!=c: e.append(f'block {i}: braces {o} vs {c}')
print('PASS' if not e else chr(10).join(f'FAIL: {x}' for x in e))
"
```

### Phase 5: Commit & Push

12. `git add docs/<chapter>/`
13. `git commit -m "📝 Fill <chapter>: <summary>"`
14. `git push origin <branch>`

### Phase 6: Merge

15. `git checkout master && git merge <branch> --no-edit`
16. `git push origin master`
17. `git branch -d <branch> && git push origin --delete <branch>`

### Phase 7: Rebuild & Deploy

18. `honkit build` (verify "generation finished with success")
19. Rebuild gh-pages:
```bash
rm -rf /tmp/gh-pages && cp -r _book /tmp/gh-pages
git checkout gh-pages
find . -maxdepth 1 -not -name '.git' -not -name '.' -not -name '_book' | xargs rm -rf
cp -r /tmp/gh-pages/* . && touch .nojekyll
git add -A && git commit -m "rebuild site with <chapter>"
git push origin gh-pages
git checkout master
```

## KaTeX Rules (Critical)

1. **No underscore in `\text{}`** — use spaces: `\text{kv heads}` not `\text{kv\_heads}`
2. **No `<` in math mode** — use `\lt`: `x_{\lt i}` not `x_{<i}`
3. **No double `||` at table start** — use single `|`
4. **Plugin name**: `"katex"` not `"-katex"` in book.json

## Common Pitfalls

- Forgot to rebuild gh-pages after merge → site is stale
- `<` in formulas → KaTeX parser error
- `\text{...}` with underscore → KaTeX parser error
- Commit to master directly without branch → fine for small fixes, use branch for new chapters
- `_book/` directory leaking into gh-pages branch → harmless, just ugly
