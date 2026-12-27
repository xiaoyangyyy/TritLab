"""Build bilingual, standalone diagrams from the checked TritLab tables.

Usage: python docs/figures/draw.py [--check]
Requires only Python 3.11. The PNG cover and screenshots are independent of this script.
"""

import csv
import math
import sys
import xml.etree.ElementTree as ET
from itertools import pairwise
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "scale" / "tables"
INK = "#102332"
GRAY = "#485f70"
DIV = "#d6e0e6"
MINT = "#007765"
ORANGE = "#bb5100"
BLUE = "#345da8"
PALETTE = {
    "FP32": "#4b6073",
    "FP16": "#3662b0",
    "INT8": "#bf5808",
    "INT4": "#8154ad",
    "T3": MINT,
}
MODES = tuple(PALETTE)
W = 1120


def table(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class Figure:
    def __init__(self, height, title, desc, language):
        self.height = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img" aria-labelledby="title desc" xml:lang="{language}">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            """<style>text{font-family:"Segoe UI",Arial,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}.mono{font-family:Consolas,"SFMono-Regular","Liberation Mono",monospace}</style>""",
        ]
        self.rect(0, 0, W, height, "#fbfdff")

    def rect(self, x, y, w, h, fill, r=0):
        self.parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{fill}"/>'
        )

    def circle(self, x, y, r, fill):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}"/>')

    def line(self, x1, y1, x2, y2, col=DIV, sw=1):
        self.parts.append(
            f'<path d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}" stroke="{col}" stroke-width="{sw}" fill="none" stroke-linecap="round"/>'
        )

    def text(
        self, x, y, label, size=22, color=INK, weight=400, anchor="start", mono=False
    ):
        klass = ' class="mono"' if mono else ""
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}"{klass}>{escape(str(label))}</text>'
        )

    def heading(self, num, title):
        self.rect(36, 33, 8, 31, MINT, 3)
        self.text(60, 59, title, 30, INK, 700)
        self.text(1080, 56, f"TRITLAB   /   {num:02d}", 18, GRAY, 600, "end", True)

    def export(self, file):
        value = "\n".join(self.parts + ["</svg>", ""]).encode("utf8")
        ET.fromstring(value)
        out = HERE / file
        if "--check" in sys.argv:
            if not out.is_file() or out.read_bytes() != value:
                raise RuntimeError(f"Regenerate {out.name} from current tables")
        else:
            out.write_bytes(value)
        print(out.name)


def arrow(f, x, y, c):
    f.line(x, y, x + 48, y, c, 2.5)
    f.line(x + 39, y - 8, x + 48, y, c, 2.5)
    f.line(x + 39, y + 8, x + 48, y, c, 2.5)


def architecture(en):
    label = lambda a, b: b if en else a
    title = label(
        "从输入到输出，三条独立的实验路径",
        "Three independent paths from input to output",
    )
    f = Figure(
        494,
        title,
        label(
            "虚拟机运行加法程序，符号规则根据新反馈更新，神经网络比较权重格式。",
            "The VM adds two numbers. Feedback changes a symbolic decision. Neural benchmarks vary weight formats.",
        ),
        "en" if en else "zh-CN",
    )
    f.heading(1, title)
    for x, v in [
        (39, label("输入与任务", "INPUT")),
        (426, label("计算过程", "COMPUTATION")),
        (814, label("可观察的结果", "OUTPUT")),
    ]:
        f.text(x, 111, v, 18, GRAY, 600)
    f.line(36, 130, 1084, 130)
    lines = [
        (
            BLUE,
            "#eaf0fd",
            label("三进制虚拟机", "Ternary VM"),
            "add.tasm",
            label("加载两个 9 trit 字", "Load two 9-trit words"),
            "LD   →   ADD   →   ST",
            label("寄存器 R2 写入 13", "R2 contains 13"),
            "000000+++  =  9 + 3 + 1",
        ),
        (
            MINT,
            "#ddf5ee",
            label("手写数字 8", "Handwritten 8"),
            label("8 × 8 像素", "8 × 8 pixels"),
            label("识别符号，更新规则", "Update a symbol rule"),
            label("S024  收到一次 B 反馈", "S024 gets one B vote"),
            label("动作 A 变为暂缓", "Act → defer"),
            "P(A)   75%  →  60%",
        ),
        (
            ORANGE,
            "#fff0df",
            label("下一字符预测", "Next character"),
            "The king …",
            label("训练五种权重格式", "Train five weight formats"),
            "FP32 · FP16 · INT8 · INT4 · T3",
            label("测量速度、大小与质量", "Compare cost and quality"),
            label("吞吐 · 显存 · 文件 · PPL", "Speed · VRAM · file · PPL"),
        ),
    ]
    for i, (col, bg, a, b, c, d, e, g) in enumerate(lines):
        y = 190 + 118 * i
        if i > 0:
            f.line(36, y - 59, 1084, y - 59)
        f.rect(36, y - 34, 68, 68, bg, 15)
        if i == 0:
            f.rect(50, y - 18, 40, 36, col, 6)
            for n in range(3):
                for s in (-1, 1):
                    f.line(56 + 14 * n, y + s * 18, 56 + 14 * n, y + s * 23, col, 3)
                    f.line(
                        70 + s * 20,
                        y - 12 + 12 * n,
                        70 + s * 24,
                        y - 12 + 12 * n,
                        col,
                        3,
                    )
            f.text(70, y + 6, "±", 24, "white", 700, "middle")
        elif i == 1:
            glyph = ["01110", "11011", "10001", "01110", "10001", "11011", "01110"]
            for row, seq in enumerate(glyph):
                for k, v in enumerate(seq):
                    if v == "1":
                        f.rect(53 + 7 * k, y - 24 + 7 * row, 6, 6, col, 1.2)
        else:
            for j, h in enumerate((16, 32, 23, 42)):
                f.rect(49 + j * 12, y + 20 - h, 8, h, col, 2)
        for x, t, sub in [(125, a, b), (426, c, d), (814, e, g)]:
            f.text(x, y - 5, t, 22 if en else 24, INK, 650)
            f.text(x, y + 29, sub, 19 if en else 20, GRAY, 400)
        arrow(f, 336, y, col)
        arrow(f, 728, y, col)
    f.export("paths" + ("-en" if en else "") + ".svg")


def allocation(en, summary):
    label = lambda a, b: b if en else a
    same = [r for r in summary if r["kind"] == "width"]
    width = max(int(r["d"]) for r in same)
    rows = {r["mode"]: r for r in same if int(r["d"]) == width}
    assert set(rows) == set(MODES)
    params = int(rows["T3"]["params"])
    assert all(int(r["params"]) == params for r in rows.values())
    title = label(
        f"{params:,} 个参数，文件和显存各占多少？",
        f"{params:,} parameters, three different footprints",
    )
    f = Figure(
        470,
        title,
        label(
            "部署文件、训练工作区与逐字解码工作区。每列都从零开始，按各自的最大值缩放。",
            "Model file, training arena and KV decoding arena. Each column has a separate linear scale from zero.",
        ),
        "en" if en else "zh-CN",
    )
    f.heading(2, title)
    fields = [
        ("bytes", label("部署文件", "Model file")),
        ("train_mem", label("训练工作区", "Training arena")),
        ("decode_mem", label("解码工作区", "Decode arena")),
    ]
    f.text(39, 113, label("格式", "Format"), 19, GRAY, 600)
    f.line(36, 130, 1084, 130)
    f.rect(22, 353, 1076, 54, "#e1f5ef", 8)
    for i, mode in enumerate(MODES):
        y = 164 + 54 * i
        f.circle(42, y, 5.8, PALETTE[mode])
        f.text(58, y + 7, mode, 22, PALETTE[mode] if mode == "T3" else INK, 700)
    for j, (key, header) in enumerate(fields):
        x = 151 + j * 321
        f.text(x, 113, header, 21, INK, 650)
        f.text(x + 281, 113, "MiB", 18, GRAY, 500, "end")
        values = {k: int(r[key]) / (1 << 20) for k, r in rows.items()}
        for i, m in enumerate(MODES):
            y = 164 + 54 * i
            f.rect(x, y - 9, 165, 18, "#e3ebf1", 3)
            f.rect(x, y - 9, 165 * values[m] / max(values.values()), 18, PALETTE[m], 3)
            f.text(
                x + 281,
                y + 7,
                f"{values[m]:,.2f}",
                21,
                MINT if m == "T3" else INK,
                700 if m == "T3" else 500,
                "end",
            )
    f.line(36, 420, 1084, 420)
    f.text(
        38,
        450,
        label(
            "每列单独从零起算。工作区包含权重与本阶段所需的缓冲，不含驱动和上下文。",
            "Independent zero-based scales. Arenas include weights and buffers, excluding driver and context overhead.",
        ),
        18,
        GRAY,
    )
    f.export("memory" + ("-en" if en else "") + ".svg")


def quality(en, paired, summary):
    label = lambda a, b: b if en else a
    ref = "FP16"
    title = label(
        "相对 FP16，三值模型的测试困惑度如何变化？",
        "How does test perplexity change relative to FP16?",
    )
    f = Figure(
        546,
        title,
        label(
            "相对变化为三值测试困惑度除以 FP16 测试困惑度再减一。每个观测点的竖线是配对 95% 区间。",
            "Relative change is T3 perplexity divided by FP16 perplexity minus one. Whiskers are paired 95% intervals.",
        ),
        "en" if en else "zh-CN",
    )
    f.heading(3, title)
    data = {}
    for r in paired:
        if r["baseline"] != ref:
            continue
        item = [100 * (2 ** float(r[k]) - 1) for k in ("bpc_diff", "bpc_lo", "bpc_hi")]
        assert item[1] <= item[0] <= item[2] and math.isclose(
            item[0], float(r["ppl_change"]) * 100, abs_tol=1e-7
        )
        assert int(r["n"]) == 6
        data[r["kind"], int(r["level"])] = item
    maximum = max(abs(q) for v in data.values() for q in v)
    step = 5 if maximum < 14.8 else 10 if maximum < 29.5 else 15
    ymax = step * 3
    assert maximum <= ymax
    y = lambda v: 277 - v / ymax * 132
    for half, kind in enumerate(("width", "slot")):
        left = 86 + half * 550
        right = left + 432
        f.text(
            left,
            112,
            label("同参数量", "Equal parameter counts")
            if not half
            else label("同存储上限", "Equal storage limits"),
            23,
            INK,
            700,
        )
        pts = sorted(
            (level, vals) for (which, level), vals in data.items() if which == kind
        )
        assert len(pts) >= 6
        ns = {
            int(r["level"]): int(r["params"]) if not half else int(r["level"])
            for r in summary
            if r["kind"] == kind and r["mode"] == "T3"
        }
        logmin, logmax = map(math.log2, (min(ns.values()), max(ns.values())))
        positions = {
            d: left
            + 12
            + (right - left - 24) * (math.log2(n) - logmin) / (logmax - logmin)
            for d, n in ns.items()
        }
        x = positions.__getitem__
        f.rect(left, y(0), right - left, 132, "#e8f7f2")
        for tick in (-3, -2, -1, 0, 1, 2, 3):
            v = tick * step
            yy = y(v)
            f.line(
                left,
                yy,
                right,
                yy,
                "#8396a2" if not tick else DIV,
                1.8 if not tick else 1,
            )
            f.text(
                left - 11, yy + 6, "0" if not tick else f"{v:+}%", 17, GRAY, 500, "end"
            )
        for (u, one), (v, two) in pairwise(pts):
            f.line(x(u), y(one[0]), x(v), y(two[0]), "#8495a3", 2)
        for i, (level, (mu, lo, hi)) in enumerate(pts):
            xx = x(level)
            co = ORANGE if lo > 0 else MINT if hi < 0 else "#596b7d"
            f.line(xx, y(lo), xx, y(hi), co, 2.4)
            for at in [lo, hi]:
                f.line(xx - 5, y(at), xx + 5, y(at), co, 2)
            f.circle(xx, y(mu), 7, "white")
            f.circle(xx, y(mu), 5.5, co)
            if half:
                tick = (
                    f"{level / 2**20:g}"
                    if level >= 1 << 20
                    else ("¼" if level == 262144 else "½")
                )
            else:
                if i % 2 and i != len(pts) - 1:
                    continue
                p = ns[level] / 10**6
                tick = f"{p:.2f}" if p < 1 else f"{p:.1f}"
            f.text(xx, 436, tick, 17, INK, 500, "middle")
        caption = (
            label("参数量（百万）", "Parameters (millions)")
            if not half
            else label("文件上限（MiB）", "File limit (MiB)")
        )
        f.text((left + right) / 2, 466, caption, 19, GRAY, 500, "middle")
    f.line(37, 485, 1083, 485)
    for col, x, title in [
        (MINT, 44, label("T3 更低", "Lower for T3")),
        (ORANGE, 240, label("FP16 更低", "Lower for FP16")),
        ("#596b7d", 460, label("区间含零", "Includes zero")),
    ]:
        f.circle(x, 516, 6, col)
        f.text(x + 16, 523, title, 18, INK, 550)
    f.text(
        1081,
        523,
        label("竖线为六个种子的配对 95% 区间", "Paired 95% intervals, six seeds"),
        18,
        GRAY,
        450,
        "end",
    )
    f.export("quality" + ("-en" if en else "") + ".svg")


if __name__ == "__main__":
    summary = table("summary.csv")
    paired = table("paired.csv")
    for en in [False, True]:
        architecture(en)
        allocation(en, summary)
        quality(en, paired, summary)
