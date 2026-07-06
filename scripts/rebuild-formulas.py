#!/usr/bin/env python3
"""Rebuild katex-formulas.html from all chapter README.md files.

Extracts all $$...$$ and $...$ math formulas from docs/*/README.md and renders
them in a self-contained dark-themed HTML page using KaTeX CDN.

Usage:
    python3 scripts/rebuild-formulas.py
"""

import re, os
from datetime import datetime

BASE = os.path.join(os.path.dirname(__file__), '..', 'docs')

def extract_formulas():
    formulas = []
    chapters = sorted(os.listdir(BASE))
    for ch in chapters:
        path = os.path.join(BASE, ch, 'README.md')
        if not os.path.exists(path):
            continue
        with open(path) as f:
            content = f.read()
        ch_name = ch.split('-', 1)[1] if '-' in ch else ch
        
        # Block formulas: $$...$$
        for m in re.finditer(r'\$\$(.+?)\$\$', content, re.DOTALL):
            fml = m.group(1).strip()
            if len(fml) > 2:
                formulas.append((ch_name, 'block', fml))
        
        # Inline formulas: $...$
        for m in re.finditer(r'(?<!\$)\$(?!\$)([^$]+?)\$(?!\$)', content):
            fml = m.group(1).strip()
            if len(fml) > 3 and not any(k in fml.lower() for k in ['http', 'cdn', '.py', '.md', '\\kit']):
                formulas.append((ch_name, 'inline', fml))
    return formulas


HTML_TEMPLATE = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>算法工程师知识技能手册 — 公式索引</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js"></script>
<style>
body {{ font-family: system-ui, -apple-system; max-width: 960px; margin: 0 auto; padding: 2rem; background: #0d1117; color: #c9d1d9; }}
h1 {{ border-bottom: 2px solid #30363d; padding-bottom: 0.5rem; }}
.chapter {{ margin: 1.5rem 0; padding: 1rem; background: #161b22; border-radius: 6px; border: 1px solid #30363d; }}
.chapter h2 {{ margin: 0 0 0.5rem; color: #58a6ff; font-size: 1.1rem; }}
.formula {{ margin: 0.3rem 0; padding: 0.3rem 0.5rem; }}
.formula.block {{ background: #1c2128; border-left: 3px solid #30363d; padding-left: 0.8rem; margin: 0.5rem 0; }}
.formula.block .katex {{ font-size: 1.05em; }}
.ch-label {{ color: #8b949e; font-size: 0.75rem; margin-right: 0.5rem; }}
</style>
</head>
<body>
<h1>📐 公式索引</h1>
<p>共 {count} 条公式，按章节排列。最后更新：{date}</p>
{chapters}
<script>
document.querySelectorAll('.kr').forEach(el => {{
    let text = el.textContent.slice(2,-2);
    let dm = el.parentElement.classList.contains('block');
    try {{ katex.render(text, el, {{displayMode: dm, throwOnError: false}}); }}
    catch(e) {{ el.textContent = '[Err] ' + text; }}
}});
</script>
</body></html>
'''


def main():
    formulas = extract_formulas()
    date_str = datetime.utcnow().strftime("%Y-%m-%d")
    
    chapters_html = []
    current_ch = ""
    for ch_name, ftype, fml in formulas:
        if ch_name != current_ch:
            if current_ch:
                chapters_html.append('</div>\n')
            current_ch = ch_name
            chapters_html.append(f'<div class="chapter"><h2>{ch_name}</h2>\n')
        
        esc = fml.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        klass = 'block' if ftype == 'block' else 'inline'
        chapters_html.append(f'<div class="formula {klass}"><span class="ch-label">{klass}</span><span class="kr">$${esc}$$</span></div>\n')
    
    chapters_html.append('</div>\n')
    
    html = HTML_TEMPLATE.format(
        count=len(formulas),
        date=date_str,
        chapters=''.join(chapters_html)
    )
    
    outpath = os.path.join(os.path.dirname(__file__), '..', 'katex-formulas.html')
    with open(outpath, 'w') as f:
        f.write(html)
    
    print(f'✅ Generated katex-formulas.html: {len(formulas)} formulas from {len(set(c for c,_,_ in formulas))} chapters')


if __name__ == '__main__':
    main()
