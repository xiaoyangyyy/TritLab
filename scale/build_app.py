"""Bundle the offline report UI, structured measurements and trained TDL1 models."""

import argparse
import base64
import csv
import json
from pathlib import Path

from analyze import save_csv
from audit import run_id, strict_json
from codec import parse
from spec import MODES, ROOT, corpus, fit_width, sha


def numeric(x):
    if x is None or x == "":
        return None
    try:
        return int(x)
    except ValueError:
        try:
            return float(x)
        except ValueError:
            return x


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k: numeric(v) for k, v in r.items()} for r in csv.DictReader(f)]


def memory_data(folder, summary, strict=True):
    memory = []
    seen = set()
    for s in summary:
        d, m = s["d"], s["mode"]
        if (d, m) in seen:
            continue
        seen.add((d, m))
        for phase in ("train", "prefill", "decode"):
            name = f"d{d:04d}-{m}-{phase}.json"
            path = folder / name
            if not path.exists() and not strict:
                continue
            r = strict_json(path)
            if (r["d"], r["mode"], r["phase"]) != (d, m, phase):
                raise ValueError(name)
            if r["arena"] != s[phase + "_mem"]:
                raise ValueError("allocation changed " + name)
            points = r["samples"]
            if len(points) < 5:
                raise ValueError("incomplete PDH samples")
            for kind in ["dedicated", "shared", "total"]:
                if r[kind + "_peak"] != max(x[kind] for x in points[:-1]):
                    raise ValueError("counter " + kind)
            memory.append({k: v for k, v in r.items() if k not in ("gpu", "samples")})
    return memory


def encode_models(folder, preview):
    weights = {}
    for kind in ("width", "slot"):
        table = {}
        for m in MODES:
            d = 96 if kind == "width" else fit_width(1048576, m)
            rid = run_id(d, m, 101)
            path = folder / "weights" / (rid + ".tdl")
            if preview and not path.exists():
                break
            data = path.read_bytes()
            meta = strict_json(folder / (rid + ".json"))
            if parse(data) != (d, m, len(data)) or meta["model_sha256"] != sha(data):
                raise ValueError(path)
            table[m] = base64.b64encode(data).decode("ascii")
        if len(table) == 5:
            weights[kind] = table
    return weights


def payload(folder, table_folder, preview, write_memory=True):
    data = strict_json(table_folder / "results.json")
    data["preview"] = preview
    data["memory"] = memory_data(ROOT / "memory", data["summary"], not preview)
    if data["memory"] and write_memory:
        save_csv(table_folder / "process_memory.csv", data["memory"])
    data["bounded"] = read_rows(table_folder / "bounded.csv")
    data["efficiency"] = read_rows(table_folder / "efficiency.csv")
    data["targets"] = read_rows(table_folder / "targets.csv")
    data["lr"] = read_rows(table_folder / "lr_sensitivity.csv")
    data["lr_pairs"] = read_rows(table_folder / "lr_pairs.csv")
    data["integer_paths"] = read_rows(table_folder / "integer_paths.csv")
    for span in (1024, 4096):
        key = f"resample_{span}"
        data[key] = read_rows(table_folder / (key + ".csv"))
    data["vocab"] = corpus()[3]
    widths = [q for q in data["summary"] if q["kind"] == "width" and q["mode"] == "T3"]

    def ratio(q):
        a = next(
            z
            for z in data["summary"]
            if z["kind"] == "width" and z["mode"] == "FP32" and z["d"] == q["d"]
        )
        return a["bytes"] / q["bytes"]

    data["lead"] = (
        f"同参数量下，FP32 与三值的文件大小比从 {ratio(widths[0]):.2f} 倍升至 {ratio(widths[-1]):.2f} 倍。预测质量、训练和解码分开比较。"
    )
    data["scope"] = (
        "这是阶段版，只汇总五种格式均已完成的对照。种子数量见页首。还在测量的项目暂不计入统计。"
        if preview
        else "主实验含 444 次训练，覆盖 9 档宽度与 6 档空间。看过部分早期结果后，新增两档宽度与两档容量，共 120 次训练。原方案趋势与合并趋势均可导出。另有 360 次独立学习率对照，未并入主图。"
    )
    if not preview:
        if len(data["individual"]) != 564 or len(widths) != 11 or len(data["summary"]) != 95:
            raise ValueError("incomplete sweep")
        if (
            len(data["memory"]) != 282
            or len(data["bounded"]) != 40
            or len(data["lr"]) != 120
            or len(data["lr_pairs"]) != 96
        ):
            raise ValueError("incomplete supporting experiments")
        if len(data["efficiency"]) != 95 or len(data["targets"]) != 25:
            raise ValueError("missing time or threshold comparisons")
        if len(data["integer_paths"]) != 63 or any(
            len(data[f"resample_{span}"]) != 152 for span in (1024, 4096)
        ):
            raise ValueError("incomplete integer arithmetic or resampling experiments")
    return data


def as_json(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )


def build(folder=ROOT / "runs", tables=ROOT / "tables", out=None, preview=False):
    data = payload(folder, tables, preview)
    weights = encode_models(folder, preview)
    page = (ROOT / "scale.html").read_text("utf8")
    if preview:
        page = page.replace("六个训练种子", "已完成的配对训练种子").replace("六个种子间", "已完成种子间")
        page = page.replace("独立进程重放，读取", "独立进程重放（补测中），读取")
    script = "\n".join(
        (ROOT / f).read_text("utf8")
        for f in ["app.js", "views.js", "charts.js", "capacity.js", "support.js", "try.js"]
    )
    vals = {
        "STYLE": (ROOT / "scale.css").read_text("utf8"),
        "DATA": as_json(data),
        "WEIGHTS": as_json(weights),
        "APP": script,
        "ENGINE": (ROOT / "trial_worker.js").read_text("utf8"),
    }
    for key, val in vals.items():
        tag = "@@" + key + "@@"
        if page.count(tag) != 1:
            raise ValueError(tag)
        page = page.replace(tag, val)
    out = out or ROOT / ("preview.html" if preview else "TritLab-Scale.html")
    out.write_text(page, "utf8")
    print(out.name, out.stat().st_size, "bytes", len(data["summary"]), "rows", list(weights))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    build(tables=ROOT / ("preview" if a.preview else "tables"), out=a.out, preview=a.preview)
