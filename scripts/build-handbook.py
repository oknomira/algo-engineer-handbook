#!/usr/bin/env python3.8
"""Build the handbook as a single output artifact.

Uses Node.js + KaTeX (npm) for server-side math rendering.

Usage:
    python3.8 scripts/build-handbook.py

Output: handbook.html (in repo root) — self-contained, KaTeX-rendered, ~1.7MB

For PDF: open handbook.html in any browser → Ctrl+P → Save as PDF.
(Browser print engines handle large documents better than server-side tools.)

Dependencies:
    npm:  katex (npm install katex)
    pip:  markdown (python3.8 -m pip install markdown)
"""

import re, os, sys, subprocess
from datetime import datetime

try:
    import markdown
except ImportError:
    print("⚠️  Install: python3.8 -m pip install markdown")
    sys.exit(1)

BASE = os.path.join(os.path.dirname(__file__), '..', 'docs')
OUT = os.path.join(os.path.dirname(__file__), '..')
RENDER_JS = os.path.join(os.path.dirname(__file__), 'render-math.js')

CHAPTERS = [
    ('01-数学基础', '01 数学基础'),
    ('02-大模型基础结构', '02 大模型基础结构'),
    ('03-Pretrain', '03 预训练 (Pretrain)'),
    ('04-Continue-Pretrain', '04 持续预训练 (CPT)'),
    ('05-PEFT', '05 参数高效微调 (PEFT)'),
    ('06-SFT', '06 监督微调 (SFT)'),
    ('07-RL', '07 强化学习 (RL)'),
    ('08-分布式训练', '08 大规模分布式训练'),
    ('09-推理', '09 推理优化'),
    ('10-Agent', '10 Agent 与大模型应用'),
    ('11-常用算法细讲', '11 常用算法细讲'),
    ('12-框架指南', '12 常用框架指南'),
    ('13-参考文献', '13 参考文献与延伸阅读'),
]


def katex_render(latex, display=False):
    """Render LaTeX to HTML via Node.js KaTeX."""
    args = ['node', RENDER_JS]
    if display:
        args.append('--display')
    try:
        r = subprocess.run(args, input=latex, capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            return r.stdout
        else:
            return f'<span class="katex-error">[KaTeX: {r.stderr.strip()[:80]}]</span>'
    except Exception as e:
        return f'<span class="katex-error">[KaTeX: {str(e)[:80]}]</span>'


def render_math(text):
    """Render inline $...$ and block $$...$$ with server-side KaTeX (Node.js)."""
    # Block formulas: $$...$$
    def repl_block(m):
        return katex_render(m.group(1), display=True)

    text = re.sub(r'\$\$(.+?)\$\$', repl_block, text, flags=re.DOTALL)

    # Inline formulas: $...$
    def repl_inline(m):
        inner = m.group(1)
        if len(inner.strip()) < 1 or any(k in inner.lower() for k in ['http', 'cdn', '.py', '.md']):
            return m.group(0)
        return katex_render(inner, display=False)

    text = re.sub(r'(?<!\$)\$(?!\$)(.+?)\$(?!\$)', repl_inline, text)
    return text


def convert_chapter(ch_dir, ch_title):
    """Convert a chapter README.md to HTML."""
    path = os.path.join(BASE, ch_dir, 'README.md')
    if not os.path.exists(path):
        return f'<p class="error">File not found: {path}</p>'

    with open(path) as f:
        md_content = f.read()

    # Remove the front-matter title (first # heading)
    md_content = re.sub(r'^# .+\n\n', '', md_content, count=1)

    # Render KaTeX formulas before markdown conversion
    md_content = render_math(md_content)

    # Extract ```mermaid blocks BEFORE markdown conversion (codehilite hijacks them)
    mermaid_blocks = {}
    def stash_mermaid(m):
        key = f'<!--MERMAID_{len(mermaid_blocks)}-->'
        mermaid_blocks[key] = m.group(1)
        return f'\n{key}\n'  # blank lines around to prevent markdown paragraph wrapping

    md_content = re.sub(
        r'```mermaid\n(.+?)```',
        stash_mermaid,
        md_content,
        flags=re.DOTALL
    )

    # Convert markdown to HTML
    html = markdown.markdown(
        md_content,
        extensions=['fenced_code', 'tables', 'codehilite', 'toc']
    )

    # Restore mermaid blocks: replace HTML comments with <pre class="mermaid">
    for key, content in mermaid_blocks.items():
        html = html.replace(key, f'<pre class="mermaid">{content}</pre>')

    return html


def build_html():
    """Build single-page HTML."""
    date_str = datetime.utcnow().strftime("%Y-%m-%d")

    # Read KaTeX CSS for math rendering (hides katex-mathml raw LaTeX)
    katex_css_path = os.path.join(os.path.dirname(__file__), '..', 'node_modules', 'katex', 'dist', 'katex.min.css')
    try:
        with open(katex_css_path) as f:
            katex_css = f.read()
    except FileNotFoundError:
        katex_css = '/* KaTeX CSS not found */'
        print('⚠️  KaTeX CSS not found — math rendering may show raw LaTeX alongside rendered formulas')

    chapters_html = []
    toc_entries = []
    for ch_dir, ch_title in CHAPTERS:
        toc_entries.append(f'<li><a href="#{ch_dir}">{ch_title}</a></li>')
        content = convert_chapter(ch_dir, ch_title)
        chapters_html.append(f'''
        <section id="{ch_dir}" class="chapter">
            <h2 class="chapter-title">{ch_title}</h2>
            <div class="chapter-content">{content}</div>
        </section>''')

    return f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>算法工程师知识技能手册</title>
<style>
:root {{
    --bg: #0d1117;
    --bg-card: #161b22;
    --border: #30363d;
    --text: #c9d1d9;
    --text-muted: #8b949e;
    --blue: #58a6ff;
    --code-bg: #1c2128;
}}
* {{ box-sizing: border-box; }}
body {{
    font-family: system-ui, -apple-system, sans-serif;
    max-width: 960px;
    margin: 0 auto;
    padding: 2rem 1.5rem;
    background: var(--bg);
    color: var(--text);
    line-height: 1.7;
}}
h1 {{
    font-size: 2rem;
    border-bottom: 2px solid var(--border);
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
    color: #f0f6fc;
}}
h2.chapter-title {{
    color: var(--blue);
    font-size: 1.4rem;
    margin: 2rem 0 1rem;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid var(--border);
}}
h3 {{ color: #f0f6fc; margin-top: 1.5rem; }}
h4 {{ color: #e6edf3; }}
p, li {{ color: var(--text); }}
a {{ color: var(--blue); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
blockquote {{
    border-left: 3px solid var(--blue);
    margin: 0.5rem 0;
    padding: 0.5rem 1rem;
    background: var(--bg-card);
    color: var(--text-muted);
}}
code {{
    background: var(--code-bg);
    padding: 0.15em 0.4em;
    border-radius: 3px;
    font-size: 0.9em;
}}
pre {{
    background: var(--code-bg);
    padding: 1rem;
    border-radius: 6px;
    overflow-x: auto;
    border: 1px solid var(--border);
}}
pre code {{ background: none; padding: 0; }}
table {{
    border-collapse: collapse;
    width: 100%;
    margin: 0.5rem 0;
    font-size: 0.9em;
}}
th, td {{
    padding: 0.4rem 0.8rem;
    border: 1px solid var(--border);
    text-align: left;
}}
th {{ background: var(--bg-card); color: #f0f6fc; }}
img {{ max-width: 100%; }}
.katex-error {{ color: #f85149; font-style: italic; }}
/* Mermaid diagram styles */
pre.mermaid {{
    background: transparent;
    border: none;
    padding: 0;
    overflow-x: auto;\n}}
pre.mermaid svg {{ max-width: 100%; }}
.toc {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 1rem 1.5rem;
    margin-bottom: 2rem;
}}
.toc ul {{ columns: 2; padding-left: 1.2rem; }}
.toc li {{ margin: 0.2rem 0; }}
.footer {{
    margin-top: 3rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border);
    color: var(--text-muted);
    font-size: 0.85rem;
    text-align: center;
}}
@media print {{
    body {{ max-width: none; padding: 0; background: white; color: black; }}
    .chapter {{ page-break-before: always; }}
    pre, code {{ background: #f6f8fa; color: #24292f; }}
    .toc {{ page-break-after: always; }}
    :root {{ --bg: white; --bg-card: #f6f8fa; --border: #d0d7de; --text: #24292f; }}
}}
/* === KaTeX CSS (embedded from npm katex) === */
{katex_css}
</style>
</head>
<body>
<h1>📖 算法工程师知识技能手册</h1>
<p class="footer">构建于 {date_str} · 共 {len(CHAPTERS)} 章</p>

<nav class="toc">
    <h3>目录</h3>
    <ul>{''.join(toc_entries)}</ul>
</nav>

{''.join(chapters_html)}

<div class="footer">
    <p>算法工程师知识技能手册 · 构建于 {date_str} · 共 {len(CHAPTERS)} 章</p>
</div>
<script src="assets/mermaid.min.js"></script>
<script>
document.addEventListener('DOMContentLoaded', function() {{
    mermaid.initialize({{ startOnLoad: false, theme: 'dark', securityLevel: 'loose' }});
    mermaid.run({{ querySelector: 'pre.mermaid' }});
}});
</script>
</body>
</html>'''


def main():
    # Verify Node.js + KaTeX available
    try:
        r = subprocess.run(['node', RENDER_JS], input='x^2', capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            print("⚠️  Node.js KaTeX not working — install with: npm install katex")
            print(f"    Error: {r.stderr.strip()}")
    except FileNotFoundError:
        print("⚠️  Node.js not found — install Node.js first")
        sys.exit(1)
    except Exception as e:
        print(f"⚠️  Node.js test failed: {e}")
        sys.exit(1)

    print('Building handbook...')
    html = build_html()

    html_path = os.path.join(OUT, 'handbook.html')
    with open(html_path, 'w') as f:
        f.write(html)
    print(f'✅ {html_path} ({len(html):,} bytes)')

    # Verify mermaid.min.js is available
    mermaid_path = os.path.join(OUT, 'assets', 'mermaid.min.js')
    if os.path.exists(mermaid_path):
        print(f'📊 Mermaid.js bundled ({os.path.getsize(mermaid_path)//1024} KB)')
    else:
        print('⚠️  assets/mermaid.min.js not found — diagrams will not render')

    ok = html.count('class="katex"')
    err = html.count('class="katex-error"')
    print(f'📐 {ok} formulas rendered, {err} errors')
    if err:
        print('   Run: grep -oP "\\[KaTeX: [^\\]]+" handbook.html')
    print('Done.')


if __name__ == '__main__':
    main()
