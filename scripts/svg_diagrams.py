#!/usr/bin/env python3
"""
Lightweight zero-dependency SVG diagram generator.
Generates inline SVG for flowcharts, layer diagrams, and architecture blocks.
Designed for the algo-engineer-handbook build pipeline.
"""
import html
import json
from textwrap import wrap

FONT = "sans-serif"
FONT_SIZE = 13
FONT_SIZE_SMALL = 11
BOX_RX = 6
PADDING_X = 14
PADDING_Y = 10
ARROW_COLOR = "#6b7280"
BOX_STROKE = "#374151"
BOX_FILL = "#f9fafb"
DIAMOND_FILL = "#fef3c7"
CODE_FILL = "#1f2937"
LAYER_COLORS = ["#bfdbfe", "#bbf7d0", "#fde68a", "#fecaca", "#e9d5ff"]


def estimate_text_width(text, font_size=FONT_SIZE):
    """Rough estimate: CJK ~2x width of ASCII."""
    w = 0
    for ch in text:
        w += font_size if ord(ch) > 127 else font_size * 0.55
    return w


class Diagram:
    def __init__(self):
        self.elements = []
        self.width = 0
        self.height = 0

    def add(self, el_type, **attrs):
        self.elements.append({"type": el_type, **attrs})
        return self

    def render(self, padding=20):
        """Render all elements to SVG string."""
        self._layout()
        w = self.width + 2 * padding
        h = self.height + 2 * padding
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px">']
        svg.append(f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{ARROW_COLOR}"/></marker></defs>')
        for el in self.elements:
            svg.append(self._render_el(el, padding))
        svg.append('</svg>')
        return '\n'.join(svg)

    def _layout(self):
        for el in self.elements:
            if el["type"] == "box":
                el["_x"] = el.get("x", 10)
                el["_y"] = el.get("y", 10)
                el["_w"] = el.get("w", 160)
                el["_h"] = el.get("h", 44)
            elif el["type"] == "diamond":
                el["_cx"] = el.get("cx", 100)
                el["_cy"] = el.get("cy", 50)
                el["_w"] = el.get("w", 120)
                el["_h"] = el.get("h", 60)

    def _render_el(self, el, pad):
        t = el["type"]
        if t == "box":
            return self._box(el, pad)
        elif t == "diamond":
            return self._diamond(el, pad)
        elif t == "arrow":
            return self._arrow(el, pad)
        elif t == "text":
            return self._text(el, pad)
        elif t == "rect":
            return self._rect(el, pad)
        elif t == "code_block":
            return self._code_block(el, pad)
        return ""


def flowchart(nodes, edges):
    """
    Generate a vertical flowchart SVG.

    nodes: list of {id, label, type: "box"|"diamond"}
    edges: list of {from, to, label?}
    """
    d = Diagram()
    spacing = 60
    box_w = 180
    box_h = 44
    diamond_w = 140
    diamond_h = 56

    positions = {}
    y = 10
    for i, node in enumerate(nodes):
        cx = 120
        cy = y + (diamond_h if node.get("type") == "diamond" else box_h) // 2
        positions[node["id"]] = (cx, cy)

        if node.get("type") == "diamond":
            d.add("diamond", cx=cx, cy=cy, w=diamond_w, h=diamond_h, label=node["label"], id=node["id"])
            y += diamond_h + spacing
        else:
            d.add("box", x=cx - box_w // 2, y=y, w=box_w, h=box_h, label=node["label"], id=node["id"])
            y += box_h + spacing

    d.height = y - spacing + 10

    for edge in edges:
        fx, fy = positions[edge["from"]]
        tx, ty = positions[edge["to"]]
        from_node = next(n for n in nodes if n["id"] == edge["from"])
        to_node = next(n for n in nodes if n["id"] == edge["to"])
        from_h = diamond_h if from_node.get("type") == "diamond" else box_h
        to_h = diamond_h if to_node.get("type") == "diamond" else box_h

        d.add("arrow",
              x1=fx, y1=fy + from_h // 2,
              x2=tx, y2=ty - to_h // 2,
              label=edge.get("label", ""))

    d.width = 240
    return d.render()


def layered_architecture(layers):
    """
    Generate a nested layer diagram.

    layers: list of {title, items: [str], color?}
    """
    d = Diagram()
    lpad = 10
    layer_h = 78
    title_h = 22
    item_h = 18
    spacing = 8
    total_w = 580

    y = 0
    for i, layer in enumerate(layers):
        color = layer.get("color", LAYER_COLORS[i % len(LAYER_COLORS)])
        label = layer.get("title", "")
        items = layer.get("items", [])

        # Layer box
        d.add("rect", x=0, y=y, w=total_w, h=layer_h, fill=color, rx=4)
        y += title_h

        d.add("text", x=8, y=y - 4, text=f"<b>{html.escape(label)}</b>", font_size=14)

        # Items
        x_pos = lpad + 4
        for item in items:
            tw = estimate_text_width(item, FONT_SIZE_SMALL)
            d.add("box", x=x_pos, y=y + 2, w=tw + PADDING_X,
                  h=item_h, label=item, font_size=FONT_SIZE_SMALL,
                  fill="#ffffff", stroke=color)
            x_pos += tw + PADDING_X + 10

        y += layer_h - title_h + spacing

    d.height = y
    d.width = total_w
    return d.render()


def protocol_stack(layers):
    """
    Generate a vertical protocol/architecture stack.

    layers: list of {label, items?, color?}
    """
    d = Diagram()
    w = 460
    h_per = 72
    spacing = 4

    y = 0
    for i, layer in enumerate(layers):
        color = layer.get("color", LAYER_COLORS[i % len(LAYER_COLORS)])
        d.add("rect", x=0, y=y, w=w, h=h_per - spacing, fill=color, rx=6)
        d.add("text", x=w // 2, y=y + h_per // 2 - 8, text=html.escape(layer["label"]),
              font_size=15, anchor="middle", bold=True)
        if layer.get("items"):
            sub = " · ".join(layer["items"])
            d.add("text", x=w // 2, y=y + h_per // 2 + 10, text=html.escape(sub),
                  font_size=11, anchor="middle", fill="#6b7280")
        y += h_per

    d.height = y
    d.width = w
    return d.render()


def comparison_grid(headers, rows):
    """
    Generate a table-style comparison diagram.

    headers: [str]
    rows: [[str, ...]]
    """
    d = Diagram()
    cols = len(headers)
    col_w = 160
    row_h = 36
    header_h = 42

    # Header
    y = 0
    for ci, h in enumerate(headers):
        d.add("rect", x=ci * col_w, y=y, w=col_w - 2, h=header_h,
              fill="#374151", rx=0)
        d.add("text", x=ci * col_w + col_w // 2, y=y + header_h // 2 - 8,
              text=f"<b>{html.escape(h)}</b>", font_size=13, anchor="middle", fill="#ffffff")
    y += header_h

    # Rows
    for ri, row in enumerate(rows):
        bg = "#f9fafb" if ri % 2 == 0 else "#ffffff"
        for ci, cell in enumerate(row):
            d.add("rect", x=ci * col_w, y=y, w=col_w - 2, h=row_h, fill=bg, rx=0)
            d.add("text", x=ci * col_w + col_w // 2, y=y + row_h // 2 - 6,
                  text=html.escape(str(cell)), font_size=12, anchor="middle")

            # Check marks in green
            if isinstance(cell, str) and cell.startswith("✅"):
                d.add("text", x=ci * col_w + col_w // 2, y=y + row_h // 2 - 6,
                      text=cell, font_size=14, anchor="middle", fill="#059669")
        y += row_h

    d.height = y
    d.width = cols * col_w
    return d.render()


# ─── Internal render helpers ───

def _box(self, el, pad):
    x, y = el.get("_x", 0) + pad, el.get("_y", 0) + pad
    w, h = el.get("_w", 160), el.get("_h", 44)
    fill = el.get("fill", BOX_FILL)
    stroke = el.get("stroke", BOX_STROKE)
    label = el.get("label", "")
    fs = el.get("font_size", FONT_SIZE)

    parts = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{BOX_RX}" '
             f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>']

    if label:
        lines = label.split("\\n")
        line_h = fs + 4
        total_h = len(lines) * line_h
        start_y = y + (h - total_h) // 2 + fs - 2
        for li, line in enumerate(lines):
            lx = x + w // 2
            ly = start_y + li * line_h
            parts.append(f'<text x="{lx}" y="{ly}" text-anchor="middle" '
                         f'font-family="{FONT}" font-size="{fs}" fill="#1f2937">{html.escape(line)}</text>')
    return '\n'.join(parts)


def _diamond(self, el, pad):
    cx, cy = el.get("_cx", 100) + pad, el.get("_cy", 50) + pad
    w2, h2 = el.get("_w", 120) // 2, el.get("_h", 56) // 2
    label = el.get("label", "")

    points = f"{cx},{cy - h2} {cx + w2},{cy} {cx},{cy + h2} {cx - w2},{cy}"
    parts = [f'<polygon points="{points}" fill="{DIAMOND_FILL}" '
             f'stroke="{BOX_STROKE}" stroke-width="1.5"/>']

    if label:
        parts.append(f'<text x="{cx}" y="{cy + 4}" text-anchor="middle" '
                     f'font-family="{FONT}" font-size="{FONT_SIZE_SMALL}" fill="#1f2937">{html.escape(label)}</text>')
    return '\n'.join(parts)


def _arrow(self, el, pad):
    x1, y1 = el["x1"] + pad, el["y1"] + pad
    x2, y2 = el["x2"] + pad, el["y2"] + pad
    label = el.get("label", "")

    parts = [f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
             f'stroke="{ARROW_COLOR}" stroke-width="1.5" marker-end="url(#arrow)"/>']

    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2 - 6
        parts.append(f'<text x="{mx}" y="{my}" text-anchor="middle" '
                     f'font-family="{FONT}" font-size="{FONT_SIZE_SMALL}" fill="#6b7280">{html.escape(label)}</text>')
    return '\n'.join(parts)


def _text(self, el, pad):
    x = el.get("x", 10) + pad
    y = el.get("y", 10) + pad
    fs = el.get("font_size", FONT_SIZE)
    anchor = el.get("anchor", "start")
    fill = el.get("fill", "#1f2937")
    text = el.get("text", "")

    bold = el.get("bold", False)
    if bold:
        text = f"<b>{text}</b>"

    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
            f'font-family="{FONT}" font-size="{fs}" fill="{fill}">{text}</text>')


def _rect(self, el, pad):
    x = el.get("x", 0) + pad
    y = el.get("y", 0) + pad
    w = el.get("w", 100)
    h = el.get("h", 40)
    fill = el.get("fill", BOX_FILL)
    stroke = el.get("stroke", BOX_STROKE)
    rx = el.get("rx", BOX_RX)
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')


def _code_block(self, el, pad):
    x = el.get("x", 0) + pad
    y = el.get("y", 0) + pad
    w = el.get("w", 500)
    h = el.get("h", 200)
    code = el.get("code", "")
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{CODE_FILL}"/>'
            f'<text x="{x + 10}" y="{y + 18}" font-family="monospace" font-size="12" fill="#e5e7eb">'
            f'{html.escape(code)}</text>')


# Monkey-patch instance methods
Diagram._box = _box
Diagram._diamond = _diamond
Diagram._arrow = _arrow
Diagram._text = _text
Diagram._rect = _rect
Diagram._code_block = _code_block


# ─── Pre-built diagram generators ───

def agent_loop():
    """Generate the standard agent loop flowchart."""
    return flowchart(
        nodes=[
            {"id": "loop", "label": "while task_not_complete", "type": "diamond"},
            {"id": "obs", "label": "observation = perceive()"},
            {"id": "thought", "label": "thought = reason_about(...)"},
            {"id": "act", "label": "action = decide_action(...)"},
            {"id": "exec", "label": "result = execute(action)"},
            {"id": "append", "label": "history.append(...)"},
        ],
        edges=[
            {"from": "loop", "to": "obs"},
            {"from": "obs", "to": "thought"},
            {"from": "thought", "to": "act"},
            {"from": "act", "to": "exec"},
            {"from": "exec", "to": "append"},
        ]
    )


if __name__ == "__main__":
    # Quick test
    import sys

    if len(sys.argv) > 1:
        diagram_type = sys.argv[1]
        if diagram_type == "flowchart":
            svg = flowchart(
                nodes=[
                    {"id": "A", "label": "Start"},
                    {"id": "B", "label": "Decision?", "type": "diamond"},
                    {"id": "C", "label": "Yes Path"},
                    {"id": "D", "label": "No Path"},
                    {"id": "E", "label": "End"},
                ],
                edges=[
                    {"from": "A", "to": "B"},
                    {"from": "B", "to": "C", "label": "Yes"},
                    {"from": "B", "to": "D", "label": "No"},
                    {"from": "C", "to": "E"},
                    {"from": "D", "to": "E"},
                ]
            )
            print(svg)
        elif diagram_type == "layers":
            svg = layered_architecture([
                {"title": "① 工具层 (Tool Layer)", "items": ["Read", "Edit", "Search", "Bash"]},
                {"title": "② 状态管理层 (State)", "items": ["Token预算", "对话历史", "文件追踪"]},
                {"title": "③ 安全层 (Safety)", "items": ["权限确认", "沙箱", "审批门"]},
            ])
            print(svg)
        elif diagram_type == "stack":
            svg = protocol_stack([
                {"label": "Agent (MCP Client)", "items": ["tools/list", "tools/call", "resources/read"]},
                {"label": "Transport Layer", "items": ["stdio", "HTTP+SSE", "WebSocket"]},
                {"label": "MCP Server", "items": ["工具实现", "资源提供", "安全管理"]},
            ])
            print(svg)
        elif diagram_type == "agent_loop":
            svg = agent_loop()
            print(svg)
        else:
            print("Unknown type. Try: flowchart layers stack agent_loop")
    else:
        print("Usage: python3 svg_diagrams.py <flowchart|layers|stack|agent_loop>")
