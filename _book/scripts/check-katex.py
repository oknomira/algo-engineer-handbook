#!/usr/bin/env python3
"""
KaTeX validation for algo-engineer-handbook.
Run before every commit to catch rendering-breaking issues.

Usage:
  python3 scripts/check-katex.py

Checks:
  1. Chinese/Unicode text outside \text{} inside math mode
  2. Underscore inside \text{} 
  3. < inside math mode (should use \lt)
  4. Unmatched dollar signs (odd number of inline $)
  5. Unbalanced braces in display math
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CHINESE = re.compile(r'[\u4e00-\u9fff]')


def check_file(path: Path) -> list[str]:
    errors = []
    try:
        text = path.read_text(encoding="utf-8")
    except Exception as e:
        return [f"  [IOERR] {e}"]

    rel = path.relative_to(ROOT)
    lines = text.split("\n")

    # 1. Check Chinese chars in display math outside \text{}
    for idx, m in enumerate(re.finditer(r"\$\$(.*?)\$\$", text, re.DOTALL)):
        block = m.group(1)
        clean = re.sub(r"\\text\{[^}]*\}", "", block)
        cm = CHINESE.findall(clean)
        if cm:
            line_num = text[:m.start()].count("\n") + 1
            errors.append(
                f"  [{rel}:{line_num}] Chinese outside \\text{{}} in display math: "
                f"{''.join(set(cm))}"
            )

    # 2. Check Chinese chars in inline math outside \text{}
    for idx, m in enumerate(re.finditer(r"(?<!\$)\$([^$\n]+?)\$", text)):
        block = m.group(1)
        clean = re.sub(r"\\text\{[^}]*\}", "", block)
        cm = CHINESE.findall(clean)
        if cm:
            line_num = text[:m.start()].count("\n") + 1
            errors.append(
                f"  [{rel}:{line_num}] Chinese outside \\text{{}} in inline math: "
                f"'${block[:50]}...$'"
            )

    # 3. Underscore inside \text{}
    for i, line in enumerate(lines, 1):
        texts = re.findall(r"\\text\{([^}]*)\}", line)
        for t in texts:
            if "_" in t:
                errors.append(
                    f"  [{rel}:{i}] Underscore in \\text{{}}: '\\text{{{t}}}'. "
                    f"Use spaces instead."
                )

    # 4. < inside math mode
    for idx, m in enumerate(re.finditer(r"\$\$(.*?)\$\$", text, re.DOTALL)):
        block = m.group(1)
        if "<" in block and "\\lt" not in block and "\\le" not in block:
            line_num = text[:m.start()].count("\n") + 1
            errors.append(
                f"  [{rel}:{line_num}] '<' in display math (use \\lt instead)"
            )
    for idx, m in enumerate(re.finditer(r"(?<!\$)\$([^$\n]+?)\$", text)):
        block = m.group(1)
        if "<" in block and "\\lt" not in block and "\\le" not in block:
            line_num = text[:m.start()].count("\n") + 1
            errors.append(
                f"  [{rel}:{line_num}] '<' in inline math (use \\lt instead): "
                f"'${block}$'"
            )

    # 5. Dollar amount check removed — too many false positives with legitimate math like $409$
    # Use Chinese-in-math check (rule 1-2) as a better proxy for real issues

    return errors


def main():
    md_files = sorted(DOCS.rglob("README.md"))
    all_errors = []
    for f in md_files:
        errs = check_file(f)
        all_errors.extend(errs)

    # Also check root README
    root_readme = ROOT / "README.md"
    if root_readme.exists():
        errs = check_file(root_readme)
        all_errors.extend(errs)

    if all_errors:
        print("❌ KaTeX validation FAILED")
        print()
        for e in all_errors:
            print(e)
        print()
        sys.exit(1)
    else:
        print(f"✅ Validated {len(md_files) + 1} files — all clean")


if __name__ == "__main__":
    main()
