#!/usr/bin/env python3.8
"""Build the handbook as a single output artifact.

Uses client-side KaTeX rendering — KaTeX JS/CSS embedded in the HTML,
formulas wrapped in <script type="math/tex"> tags, rendered by the browser.

Usage:
    python3.8 scripts/build-handbook.py

Output: handbook.html (in repo root) — self-contained, KaTeX-rendered

For PDF: open handbook.html in any browser → Ctrl+P → Save as PDF.
(Browser print engines handle large documents better than server-side tools.)

Dependencies:
    npm:  katex (npm install katex) — katex.min.js + katex.min.css embedded at build time
    pip:  markdown (python3.8 -m pip install markdown)
"""

import re, os, sys, base64
from datetime import datetime

try:
    import markdown
except ImportError:
    print("⚠️  Install: python3.8 -m pip install markdown")
    sys.exit(1)

BASE = os.path.join(os.path.dirname(__file__), '..', 'docs')
OUT = os.path.join(os.path.dirname(__file__), '..')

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
    ('14-符号说明', '14 常用符号说明'),
]


def wrap_math_client(text):
    """Wrap LaTeX formulas in <script type='math/tex'> tags for client-side KaTeX.

    Block formulas $$...$$ → <script type="math/tex; mode=display">
    Inline formulas $...$ → <script type="math/tex">
    The browser renders them with the embedded KaTeX JS on page load.
    """
    # Block formulas: $$...$$
    def repl_block(m):
        return f'<script type="math/tex; mode=display">{m.group(1)}</script>'

    text = re.sub(r'\$\$(.+?)\$\$', repl_block, text, flags=re.DOTALL)

    # Inline formulas: $...$
    def repl_inline(m):
        inner = m.group(1)
        if len(inner.strip()) < 1 or any(k in inner.lower() for k in ['http', 'cdn', '.py', '.md']):
            return m.group(0)
        return f'<script type="math/tex">{inner}</script>'

    text = re.sub(r'(?<!\$)\$(?!\$)(.+?)\$(?!\$)', repl_inline, text)
    return text


def embed_images(html):
    """Replace <img src="assets/..."> with base64 data URIs for self-contained HTML."""
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    
    def replacer(m):
        src = m.group(1)
        if src.startswith('http') or src.startswith('data:'):
            return m.group(0)  # External or already embedded
        img_path = os.path.join(base_dir, src)
        if os.path.exists(img_path):
            ext = os.path.splitext(img_path)[1].lower()
            mime = {'jpg': 'jpeg', 'jpeg': 'jpeg', 'png': 'png', 'gif': 'gif', 'webp': 'webp'}.get(ext.lstrip('.'), 'png')
            with open(img_path, 'rb') as f:
                b64 = base64.b64encode(f.read()).decode()
            return m.group(0).replace(f'src="{src}"', f'src="data:image/{mime};base64,{b64}"')
        return m.group(0)
    
    return re.sub(r'<img[^>]*src="([^"]+)"[^>]*>', replacer, html)


def convert_chapter(ch_dir, ch_title):
    """Convert a chapter README.md to HTML. Returns (html, heading_map) where
    heading_map is {heading_text: id} for h3 elements."""
    path = os.path.join(BASE, ch_dir, 'README.md')
    if not os.path.exists(path):
        return f'<p class="error">File not found: {path}</p>', {}

    with open(path) as f:
        md_content = f.read()

    # Remove the front-matter title (first # heading)
    md_content = re.sub(r'^# .+\n\n', '', md_content, count=1)

    # Extract h3 headings BEFORE KaTeX rendering (for sidebar)
    heading_texts = []
    for line in md_content.split('\n'):
        m = re.match(r'^### (.+)$', line)
        if m:
            heading_texts.append(m.group(1).strip())

    # Wrap LaTeX formulas for client-side KaTeX rendering
    md_content = wrap_math_client(md_content)

    # Convert markdown to HTML
    html = markdown.markdown(
        md_content,
        extensions=['fenced_code', 'tables', 'codehilite', 'toc']
    )

    # Embed local images as base64 data URIs
    html = embed_images(html)

    # Extract generated heading IDs and match them to heading texts
    heading_map = {}
    h3_matches = re.findall(r'<h3 id="([^"]*)">([^<]*)</h3>', html)
    # Align heading_texts with h3_matches (both ordered by appearance)
    for i, (hid, _) in enumerate(h3_matches):
        if i < len(heading_texts):
            heading_map[heading_texts[i]] = hid

    return html, heading_map


def build_html():
    """Build single-page HTML."""
    date_str = datetime.utcnow().strftime("%Y-%m-%d")

    # Read KaTeX CSS and JS for client-side math rendering
    katex_dir = os.path.join(os.path.dirname(__file__), '..', 'node_modules', 'katex', 'dist')
    katex_css_path = os.path.join(katex_dir, 'katex.min.css')
    katex_js_path = os.path.join(katex_dir, 'katex.min.js')
    try:
        with open(katex_css_path) as f:
            katex_css = f.read()
    except FileNotFoundError:
        katex_css = '/* KaTeX CSS not found */'
    try:
        with open(katex_js_path) as f:
            katex_js = f.read()
    except FileNotFoundError:
        katex_js = '/* KaTeX JS not found */'

    chapters_html = []
    toc_entries = []
    for ch_dir, ch_title in CHAPTERS:
        content, heading_map = convert_chapter(ch_dir, ch_title)
        if heading_map:
            sub_items = ''.join(
                f'<li class="sub-item"><a href="#{hid}">{h}</a></li>'
                for h, hid in heading_map.items()
            )
            toc_entries.append(
                f'<li><details><summary><a href="#{ch_dir}">{ch_title}</a></summary>'
                f'<ul class="sub-toc">{sub_items}</ul></details></li>'
            )
        else:
            toc_entries.append(f'<li><a href="#{ch_dir}">{ch_title}</a></li>')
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
    background: var(--bg);
    color: var(--text);
    line-height: 1.7;
    margin: 0;
    padding: 0;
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
    font-family: 'Cascadia Code', 'Fira Code', 'JetBrains Mono', 'Consolas', 'Courier New', monospace;
}}
pre {{
    background: var(--code-bg);
    padding: 1rem;
    border-radius: 6px;
    overflow-x: auto;
    border: 1px solid var(--border);
    font-family: 'DejaVu Sans Mono', 'Liberation Mono', 'Consolas', 'Courier New', monospace, monospace;
    line-height: 1.3;
    white-space: pre;
    font-size: 0.8em;
    tab-size: 4;
}}
pre code {{
    background: none;
    padding: 0;
    font-size: inherit;
    line-height: inherit;
    white-space: inherit;
}}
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
.footer {{
    margin-top: 3rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border);
    color: var(--text-muted);
    font-size: 0.85rem;
    text-align: center;
}}
.sidebar {{
    position: fixed;
    left: 0;
    top: 0;
    width: 250px;
    height: 100vh;
    overflow-y: auto;
    background: var(--bg-card);
    border-right: 1px solid var(--border);
    padding: 1.5rem 1rem;
    z-index: 100;
    font-size: 0.85rem;
}}
.sidebar h3 {{
    font-size: 0.95rem;
    color: #f0f6fc;
    margin: 0 0 0.8rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid var(--border);
}}
.sidebar ul {{
    list-style: none;
    padding: 0;
    margin: 0;
}}
.sidebar li {{
    margin: 0.15rem 0;
}}
.sidebar a {{
    display: block;
    padding: 0.25rem 0.5rem;
    border-radius: 3px;
    color: var(--text-muted);
    text-decoration: none;
    transition: background 0.15s, color 0.15s;
}}
.sidebar a:hover {{
    background: var(--border);
    color: #f0f6fc;
}}
.sidebar details {{
    margin: 0;
}}
.sidebar summary {{
    cursor: pointer;
    padding: 0.25rem 0.5rem;
    border-radius: 3px;
    color: var(--text-muted);
    font-weight: 500;
    list-style: none;
    display: flex;
    align-items: baseline;
    gap: 0;
}}
.sidebar summary::-webkit-details-marker {{
    display: none;
}}
.sidebar summary::before {{
    content: '▸ ';
    font-size: 0.7rem;
    color: var(--text-muted);
    transition: transform 0.15s;
    display: inline-block;
}}
.sidebar details[open] > summary::before {{
    content: '▾ ';
}}
.sidebar summary:hover {{
    background: var(--border);
    color: #f0f6fc;
}}
.sidebar summary a {{
    color: inherit;
    text-decoration: none;
}}
.sidebar .sub-toc {{
    padding-left: 1.2rem;
    margin: 0.1rem 0 0.3rem;
    border-left: 1px solid var(--border);
}}
.sidebar .sub-item {{
    font-size: 0.78rem;
    color: var(--text-muted);
    padding: 0;
    line-height: 1.4;
}}
.sidebar .sub-item a {{
    display: block;
    padding: 0.1rem 0.3rem;
    color: inherit;
    text-decoration: none;
    border-radius: 2px;
}}
.sidebar .sub-item a:hover {{
    background: var(--border);
    color: #f0f6fc;
}}
.main-content {{
    margin-left: 270px;
    max-width: 960px;
    padding: 2rem 1.5rem;
}}
/* === Hamburger toggle (checkbox hack, no JS) === */
.sidebar-toggle {{
    display: none;
    position: fixed;
    top: 0.5rem;
    left: 0.5rem;
    z-index: 200;
    background: var(--bg-card);
    border: 1px solid var(--border);
    color: var(--text);
    font-size: 1.4rem;
    padding: 0.3rem 0.6rem;
    border-radius: 4px;
    cursor: pointer;
    line-height: 1;
}}
#sidebar-cb {{ display: none; }}
@media (max-width: 900px) {{
    .sidebar-toggle {{ display: block; }}
    .sidebar {{
        position: fixed;
        left: -280px;
        top: 0;
        width: 270px;
        height: 100vh;
        max-height: 100vh;
        overflow-y: auto;
        z-index: 150;
        border-right: 1px solid var(--border);
        border-bottom: none;
        transition: left 0.2s ease;
    }}
    .sidebar ul {{ columns: 1; }}
    #sidebar-cb:checked ~ .sidebar {{
        left: 0;
    }}
    #sidebar-cb:checked ~ .sidebar-overlay {{
        display: block;
    }}
    .sidebar-overlay {{
        display: none;
        position: fixed;
        inset: 0;
        background: rgba(0,0,0,0.5);
        z-index: 140;
    }}
    .main-content {{
        margin-left: 0;
        max-width: 100%;
        padding: 3rem 1rem 1.5rem;
    }}
    h1 {{ font-size: 1.5rem; }}
    h2.chapter-title {{ font-size: 1.2rem; }}
    h3 {{ font-size: 1.05rem; }}
    table {{
        display: block;
        overflow-x: auto;
        -webkit-overflow-scrolling: touch;
    }}
    pre {{
        font-size: 0.7em;
        padding: 0.6rem;
        border-radius: 4px;
    }}
    .katex-display {{ font-size: 0.92em; }}
}}
@media (max-width: 480px) {{
    .main-content {{ padding: 2.8rem 0.6rem 1rem; }}
    h1 {{ font-size: 1.3rem; }}
    h2.chapter-title {{ font-size: 1.1rem; }}
    pre {{ font-size: 0.65em; padding: 0.4rem; }}
    table {{ font-size: 0.78em; }}
    th, td {{ padding: 0.25rem 0.4rem; }}
    .katex-display {{ font-size: 0.82em; }}
    .sidebar-toggle {{ font-size: 1.2rem; padding: 0.2rem 0.5rem; }}
}}
@media print {{
    .sidebar {{ display: none; }}
    .main-content {{ margin-left: 0; max-width: none; padding: 0; }}
    body {{ max-width: none; padding: 0; background: white; color: black; }}
    .chapter {{ page-break-before: always; }}
    pre, code {{ background: #f6f8fa; color: #24292f; }}
    :root {{ --bg: white; --bg-card: #f6f8fa; --border: #d0d7de; --text: #24292f; }}
}}
/* === KaTeX CSS (embedded from npm katex) === */
{katex_css}
/* === Client-side KaTeX style tweaks === */
.katex-display {{ overflow-x: auto; overflow-y: hidden; }}
.katex-display > .katex {{ max-width: 100%; }}
.katex-error {{ color: #f85149; font-style: italic; }}
</style>
</head>
<body>
<input type="checkbox" id="sidebar-cb">
<label for="sidebar-cb" class="sidebar-toggle" aria-label="目录">☰</label>
<label for="sidebar-cb" class="sidebar-overlay"></label>
<nav class="sidebar">
    <h3>📖 目录</h3>
    <ul>{''.join(toc_entries)}</ul>
</nav>

<div class="main-content">
<h1>📖 算法工程师知识技能手册</h1>
<p class="footer">构建于 {date_str} · 共 {len(CHAPTERS)} 章</p>

{''.join(chapters_html)}

<div class="footer">
    <p>算法工程师知识技能手册 · 构建于 {date_str} · 共 {len(CHAPTERS)} 章</p>
</div>
</div>

<!-- === KaTeX JS (embedded for client-side rendering) === -->
<script>
{katex_js}
</script>
<script>
(function() {{
    var formulas = document.querySelectorAll('script[type^="math/tex"]');
    for (var i = 0; i < formulas.length; i++) {{
        var el = formulas[i];
        var display = el.type.indexOf('display') !== -1;
        var span = document.createElement('span');
        el.parentNode.replaceChild(span, el);
        try {{
            katex.render(el.textContent, span, {{
                displayMode: display,
                throwOnError: false
            }});
        }} catch(e) {{
            span.textContent = '[KaTeX: ' + e.message.slice(0, 80) + ']';
            span.className = 'katex-error';
        }}
    }}
}})();
</script>
</body>
</html>'''


def main():
    print('Building handbook...')
    html = build_html()

    html_path = os.path.join(OUT, 'handbook.html')
    with open(html_path, 'w') as f:
        f.write(html)
    print(f'✅ {html_path} ({len(html):,} bytes)')

    inline = html.count('type="math/tex"') - html.count('type="math/tex;')
    display = html.count('mode=display')
    total = inline + display
    print(f'📐 {total} formulas wrapped ({inline} inline, {display} display) — rendered client-side by browser')
    print('Done.')


if __name__ == '__main__':
    main()
