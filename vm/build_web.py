"""Build one static, offline HTML file. No Node, server or network needed."""

import argparse
import base64
import csv
import json
from pathlib import Path

from tritlab import __version__
from tritlab.asm import ISA
from tritlab.network import DEPLOY, KINDS, Model

ROOT = Path(__file__).resolve().parent
REF = [
    (
        "数据传输",
        [
            ("LI R,i · MOV R,X", "装入立即数，或复制寄存器。"),
            ("LD R,a · ST R,a", "直接读取或写入 M[a]。"),
            ("LDX R,X · STX R,X", "用 X 的值作地址。"),
            ("PUSH R · POP R", "压入或弹出数据栈。"),
        ],
    ),
    (
        "算术",
        [
            ("ADD / SUB / MUL / DIV / MOD R,X,Y", "加、减、乘、向零截断除法和对应余数。"),
            ("ADDI R,X,i", "加立即数。"),
            ("NEG / ABS / SIGN R,X", "相反数、绝对值、符号。"),
            ("MIN / MAX R,X,Y", "取较小值或较大值。"),
            ("SHL / SHR R,X,n", "乘基数的 n 次方，或向零截断地除。"),
            ("FMUL R,X,Y,n", "乘积除以基数的 n 次方，最近舍入，半值远离零。"),
            ("CMP X,Y · CLV", "只设置比较结果 S，或清除溢出标志。"),
        ],
    ),
    (
        "逻辑与分支",
        [
            ("AND / OR / CONS R,X,Y", "最小值、最大值、共识（不同则未知）。"),
            ("NOT / KNOWN R,X", "取反，或判断已知（已知 +1，未知 −1）。"),
            ("JMP t · CALL t · RET", "跳转、调用、返回。"),
            ("JZ / JN / JP / JNZ R,t", "寄存器为零、负、正、非零时跳转。"),
            ("BEQ / BLT / BGT / BOV t", "S 为零、负、正或 OV 非零时跳转。"),
        ],
    ),
    (
        "累加器与网络",
        [
            ("CLR · SETACC X · ACC R", "清空 ACC、从 X 写入、将 ACC 缩窄到 R。"),
            ("MAC X,Y · BIAS a", "将乘积或内存偏置加到 ACC。"),
            ("DOT / TDOT a,b,n", "计算两个连续向量的点积，覆盖 ACC。TDOT 要求第二向量元素为三值权重。"),
            ("ACT R,m,d,c", "将 ACC × m / d 最近舍入后截在 [−c,c]。m、d、c 为正整数。"),
            ("ARGMAX R,a,n", "返回从 a 起长度 n 的向量中首个最大值的相对位置。"),
        ],
    ),
    (
        "调试与停机",
        [("OUT R · ASSERT R,i", "记录输出，或断言 R 的值等于 i。"), ("NOP · HALT", "空操作、停机。")],
    ),
]


def build(dest):
    web = ROOT / "web"

    def read(path):
        return path.read_text(encoding="utf8")

    def get(name):
        return json.loads(read(ROOT / "results" / (name + ".json")))

    models = {}
    for kind in KINDS:
        m = Model.read(ROOT / "models" / (kind + ".tln"))
        models[kind] = dict(
            kind=kind,
            layers=[
                dict(d=layer.divisor, bias=layer.bias, w=[v for row in layer.rows for v in row])
                for layer in m.layers
            ],
        )
    digits = bytes(
        int(x) for line in read(ROOT / "data/optdigits.tes").splitlines() for x in line.split(",")
    )
    assert len(digits) == 1797 * 65
    with (ROOT / "results/predictions.csv").open() as fh:
        votes = [[int(r[k]) for k in ("label", "t3_17", "fp32_17")] for r in csv.DictReader(fh)]
    data = dict(
        knowledge={p.stem: json.loads(read(p)) for p in sorted((ROOT / "knowledge").glob("*.json"))},
        samples={p.stem: read(p) for p in sorted((ROOT / "examples").glob("*.tasm"))},
        reference=REF,
        models=models,
        test=base64.b64encode(digits).decode("ascii"),
        votes=votes,
        experiment=get("experiment"),
        timing=get("timing"),
        core=get("core"),
        verification=[get("verify-" + kind) for kind in DEPLOY],
        curves={k: get("curve-" + k) for k in KINDS},
    )
    if json.loads(read(web / "isa.json")) != ISA:
        raise ValueError("web/isa.json out of date")
    engine = read(web / "engine.js").replace('require("./isa.json")', json.dumps(ISA))
    if "require(" in engine or '"TDOT"' not in engine:
        raise ValueError("missing embedded instruction set")
    modules = ["ui", "digits", "training", "logic", "reasoning"]
    if (ROOT / "mind/webdata.py").is_file():
        from mind.webdata import browser

        data["mind"] = browser()
        modules.extend(["discovery", "mind", "lesson", "study", "domains"])
    modules.append("compare")
    scripts = "\n".join(read(web / (k + ".js")) for k in modules)
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    html = (
        read(web / "index.html")
        .replace("__VER__", __version__[:3])
        .replace("<!--__MIND__-->", read(web / "mind.html"))
        .replace("/*__CSS__*/", read(web / "style.css") + "\n" + read(web / "mind.css"))
        .replace("/*__ENGINE__*/", engine)
        .replace("/*__UI__*/", scripts)
        .replace("/*__DATA__*/{}", blob)
    )
    dest.write_text(html, encoding="utf8", newline="\n")
    print(dest, dest.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path, nargs="?", default=ROOT / "TritLab.html")
    build(parser.parse_args().dest)
