"""Generate evidence tables from checked numbers. The report narrative is maintained separately."""

import argparse

from audit import strict_json
from build_app import read_rows
from spec import MODES, ROOT, params


def fmt(v, n=2):
    return f"{v:,.{n}f}" if v is not None else "—"


def ci(lo, hi, n=4):
    return f"[{lo:+.{n}f}, {hi:+.{n}f}]" if lo is not None else "—"


def ratio(x):
    return f"{x:.2f}×"


def cap(x):
    return f"{x // 1024} KiB" if x < 1 << 20 else f"{x // (1 << 20)} MiB"


def mb(v):
    return fmt(v / (1 << 20), 3 if v < 1 << 20 else 2)


def table(headers, rows):
    def row(parts):
        return "| " + " | ".join(str(x) for x in parts) + " |"

    return "\n".join([row(headers), row(["---"] * len(headers)), *(row(q) for q in rows)])


def best(nums, low=True, n=3):
    opt = (min if low else max)(nums)
    return [("**" + fmt(x, n) + "**") if x == opt else fmt(x, n) for x in nums]


def build(folder):
    d = strict_json(folder / "results.json")
    summary = {(x["kind"], x["level"], x["mode"]): x for x in d["summary"]}
    ratios = {(x["kind"], x["level"], x["baseline"]): x for x in d["paired"]}
    mem = {
        (x["d"], x["mode"], x["phase"]): x["dedicated_peak"]
        for x in read_rows(folder / "process_memory.csv")
    }
    widths = sorted({k[1] for k in summary if k[0] == "width"})
    caps = sorted({k[1] for k in summary if k[0] == "slot"})
    group = {}

    def at(k, lvl):
        return [summary[k, lvl, m] for m in MODES]

    def matrix(kind, levels, metric, high=False, n=3):
        head = ["参数量", "宽度"] if kind == "width" else ["容量"]
        rows = []
        for v in levels:
            lab = [fmt(params(v), 0), v] if kind == "width" else [cap(v)]
            rows.append(lab + best([q[metric] for q in at(kind, v)], not high, n))
        return table(head + list(MODES), rows)

    def display(k, v):
        r = at(k, v)
        return table(
            [
                "格式",
                "参数量",
                "文件 MiB",
                "测试 PPL",
                "跨作者 PPL",
                "命中率",
                "训练 / 秒",
                "整段 / 秒",
                "逐字 / 秒",
            ],
            [
                [
                    x["mode"],
                    fmt(x["params"], 0),
                    mb(x["bytes"]),
                    fmt(x["ppl"], 3),
                    fmt(x["ood_ppl"], 3),
                    f"{x['acc'] * 100:.2f}%",
                    fmt(x["train_tps"], 0),
                    fmt(x["prefill_tps"], 0),
                    fmt(x["decode_tps"], 0),
                ]
                for x in r
            ],
        )

    for k, tiers in [("width", widths), ("slot", caps)]:
        for v in tiers:
            group[f"{k}_{v}"] = display(k, v)
        for metric in ["ppl", "ood_ppl", "train_tps", "prefill_tps", "decode_tps"]:
            high = metric.endswith("tps")
            group[f"{k}_{metric}"] = matrix(k, tiers, metric, high, 0 if high else 3)
        rows = []
        for m in MODES[:-1]:
            p0 = ratios[k, tiers[0], m]
            p1 = ratios[k, tiers[-1], m]
            tr = next(
                x for x in d["trends"] if x["kind"] == k and x["metric"] == "bpc" and x["baseline"] == m
            )
            rows.append(
                [
                    m,
                    f"{p0['bpc_diff']:+.4f}",
                    f"{p1['bpc_diff']:+.4f}",
                    ci(p1["bpc_lo"], p1["bpc_hi"]),
                    f"{tr['slope']:+.4f}",
                    ci(tr["slope_low"], tr["slope_high"]),
                    f"{tr['favorable_steps']}/{len(tiers) - 1}",
                ]
            )
        group[k + "_trend"] = table(
            ["参照", "起点差", "终点差", "终点 95% 区间", "每翻倍斜率", "斜率 95% 区间", "有利段数"],
            rows,
        )
    rows = []
    for v in widths:
        q = at("width", v)
        t = q[-1]
        rows.append(
            [
                v,
                mb(t["bytes"]),
                f"{t['bits']:.3f}",
                *[ratio(x["bytes"] / t["bytes"]) for x in q[:-1]],
                f"{100 * t['zero_rate']:.1f}%",
            ]
        )
    group["storage"] = table(
        [
            "d",
            "三值文件 MiB",
            "bit / 参数",
            "FP32 ÷ T3",
            "FP16 ÷ T3",
            "INT8 ÷ T3",
            "INT4 ÷ T3",
            "三值零权重",
        ],
        rows,
    )
    rows = []
    for v in caps:
        q = at("slot", v)
        t = q[-1]
        rows.append(
            [
                cap(v),
                *[f"{x['d']} · {fmt(x['params'] / 1e6, 2)}" for x in q],
                f"{min(x['occupancy'] for x in q) * 100:.1f}%",
            ]
        )
    group["capacity"] = table(["容量", *MODES, "最低利用率"], rows)
    rows = []
    for v in widths:
        a = summary["width", v, "T3"]
        b = summary["width", v, "FP16"]
        rows.append(
            [
                v,
                f"{100 * (a['ppl'] / b['ppl'] - 1):+.2f}%",
                *[ratio(a[k] / b[k]) for k in ("train_tps", "prefill_tps", "decode_tps")],
                *[ratio(b[k] / a[k]) for k in ("train_mem", "prefill_mem", "decode_mem")],
            ]
        )
    group["relative"] = table(
        [
            "d",
            "PPL 变化",
            "训练吞吐比",
            "整段吞吐比",
            "逐字吞吐比",
            "训练显存比¹",
            "整段显存比¹",
            "逐字显存比¹",
        ],
        rows,
    )
    for k, v in [("width", v) for v in widths] + [("slot", v) for v in caps]:
        q = at(k, v)
        rows = []
        for x in q:
            z = x["mode"]
            ix = x["d"]
            rows.append(
                [
                    z,
                    mb(x["bytes"]),
                    *[mb(x[k + "_mem"]) for k in ("train", "prefill", "decode")],
                    *[
                        mb(mem[ix, z, k]) if (ix, z, k) in mem else "—"
                        for k in ("train", "prefill", "decode")
                    ],
                    fmt(x["decode_us"], 1),
                ]
            )
        group[f"mem_{v}" if k == "width" else f"slotmem_{v}"] = table(
            [
                "格式",
                "文件",
                "训练区",
                "整段区",
                "逐字区",
                "进程训练",
                "进程整段",
                "进程逐字",
                "逐字 μs",
            ],
            rows,
        )
    efficiency = read_rows(folder / "efficiency.csv")
    if efficiency:
        rows = []
        for k, levels in [("width", widths), ("slot", caps)]:
            for v in levels:
                e = [x for x in efficiency if x["kind"] == k and x["level"] == v]
                name = f"d={v}" if k == "width" else cap(v)
                rows.append(
                    [
                        name,
                        fmt(e[0]["time_cap_s"], 3),
                        *[fmt(x["val_ppl"], 3) for x in e],
                        fmt(e[-1]["last_step"], 0),
                        f"{e[-1]['reached']}/{e[-1]['n']}",
                    ]
                )
        group["equal_time"] = table(["档位", "共同秒数", *MODES, "T3 末次步数", "T3 可评"], rows)
    if d["primary_trends"]:
        rows = []
        for k in ("width", "slot"):
            for m in MODES[:-1]:
                data = ["参数量" if k == "width" else "空间", m]
                for measure in ["primary_trends", "trends"]:
                    for metric in ["bpc", "ood_bpc"]:
                        x = next(
                            q
                            for q in d[measure]
                            if q["baseline"] == m and q["kind"] == k and q["metric"] == metric
                        )
                        data.append(f"{x['slope']:+.4f}")
                rows.append(data)
        group["primary_compare"] = table(
            ["对照", "参照", "原方案测试", "原方案跨作者", "合并测试", "合并跨作者"], rows
        )
    rows = []
    for k, levels in [("width", widths), ("slot", caps)]:
        for v in [levels[0], levels[-1]]:
            for m in MODES[:-1]:
                t = ratios[k, v, m]
                cells = []
                for speed in ["train_tps", "prefill_tps", "decode_tps"]:
                    cells.append(f"{t[speed + '_paired_median']:.3f}× · {t[speed + '_wins']}/{t['n']}")
                rows.append([f"d={v}" if k == "width" else cap(v), m, *cells])
    group["speed_wins"] = table(["档位", "参照", "训练", "批量预填充", "逐字解码"], rows)
    stable = []
    for kind, levels in [
        ("width", (64, 512, 1024, 1536, 2048)),
        ("slot", (256 << 10, 1 << 20, 8 << 20, 32 << 20)),
    ]:
        for level in levels:
            if (kind, level, "T3") not in summary:
                continue
            for mode in MODES[:-1] if level in (2048, 32 << 20) else ("FP16", "INT4"):
                row = ratios[kind, level, mode]
                if row.get("train_tps_paired_lo") is None:
                    continue
                values = []
                for metric in ("train_tps", "prefill_tps", "decode_tps"):
                    values.append(
                        f"{row[metric + '_paired_geomean']:.2f} [{row[metric + '_paired_lo']:.2f}, {row[metric + '_paired_hi']:.2f}]"
                    )
                stable.append(
                    [
                        f"d={level}" if kind == "width" else cap(level),
                        mode,
                        *values,
                        ci(row["bpc_loo_min"], row["bpc_loo_max"]),
                    ]
                )
    if stable:
        group["robust"] = table(
            ["档位", "参照", "训练倍数", "整段倍数", "逐字倍数", "逐一删种子的测试 BPC 差范围"], stable
        )
    tiers = [v for v in (64, 192, 512, 1024, 1536, 2048) if v in widths]
    rows = []
    for v in tiers:
        for x in at("width", v):
            curves = [
                c
                for c in d["curves"]
                if c["kind"] == "width" and c["level"] == v and c["mode"] == x["mode"]
            ]
            early = [next(z["val_ppl"] for z in curves if z["step"] == p) for p in (400, 1200, 2400)]
            rows.append(
                [
                    v,
                    x["mode"],
                    *[fmt(y, 3) for y in early],
                    f"{x['hits70']}/{x['n']}",
                    fmt(x["steps70"], 0),
                    fmt(x["seconds70"], 2),
                    f"{x['clip'] * 100:.1f}%",
                ]
            )
    group["learning"] = table(
        ["d", "格式", "400 步", "1,200 步", "2,400 步", "达到 7", "所需步数", "所需秒", "裁剪率"], rows
    )
    bounded = read_rows(folder / "bounded.csv")
    if bounded:
        rows = []
        for v in caps:
            q = [x for x in bounded if x["cap"] == v]
            t = q[-1]
            rows.append(
                [cap(v), *best([a["ppl"] for a in q]), t["widths"], f"{t['full_count']}/{t['seeds']}"]
            )
        group["bounded"] = table(["容量", *MODES, "三值所选宽度 × 次数", "选满本档"], rows)
    lr = read_rows(folder / "lr_sensitivity.csv")
    if lr:
        rows = []
        for k, v in [
            ("width", 192),
            ("width", 512),
            ("width", 1024),
            ("width", 2048),
            ("slot", 1 << 20),
            ("slot", 8 << 20),
        ]:
            for q in at(k, v):
                entries = [x for x in lr if x["d"] == q["d"] and x["mode"] == q["mode"]]
                chosen = entries[-1]
                rows.append(
                    [
                        v if k == "width" else cap(v),
                        q["mode"],
                        *[fmt(x["ppl"], 3) for x in entries],
                        f"{chosen['count_base']} / {chosen['count_half']} / {chosen['count_quarter']}",
                        ci(chosen["lo"], chosen["hi"]),
                    ]
                )
        group["lr"] = table(
            [
                "同宽 d 或同容量",
                "格式",
                "原值",
                "一半",
                "四分之一",
                "验证集选择后",
                "选择次数¹",
                "相对原值的 BPC 变化区间",
            ],
            rows,
        )
    comparisons = read_rows(folder / "lr_pairs.csv")
    if comparisons:
        rows = []
        for result in comparisons:
            if result["rate"] != "validation":
                continue
            cluster = [
                q for q in comparisons if all(q[h] == result[h] for h in ("kind", "level", "baseline"))
            ]
            name = f"d={result['level']}" if result["kind"] == "width" else cap(result["level"])
            rows.append(
                [
                    name,
                    result["baseline"],
                    *[f"{z['bpc_diff']:+.4f}" for z in cluster],
                    ci(result["bpc_lo"], result["bpc_hi"]),
                    f"{result['bpc_wins']}/{result['n']}",
                    f"{result['ood_bpc_diff']:+.4f}",
                ]
            )
        group["lr_pairs"] = table(
            [
                "档位",
                "参照",
                "原值",
                "一半",
                "四分之一",
                "选择后",
                "选择后 95% 区间",
                "胜出次数",
                "跨作者差",
            ],
            rows,
        )
    targets = read_rows(folder / "targets.csv")
    if targets:
        group["targets"] = table(
            [
                "目标 PPL ≤",
                "格式",
                "达标",
                "选中宽度 × 次数",
                "文件 MiB",
                "训练显存 MiB",
                "逐字 / 秒",
                "验证 PPL",
                "测试 PPL",
            ],
            [
                [
                    q["target"],
                    q["mode"],
                    f"{q['hits']}/{q['n']}",
                    q["widths"] or "—",
                    mb(q["bytes"]) if q["bytes"] is not None else "—",
                    mb(q["train_mem"]) if q["train_mem"] is not None else "—",
                    fmt(q["decode_tps"], 0),
                    fmt(q["val_ppl"], 3),
                    fmt(q["ppl"], 3),
                ]
                for q in targets
            ],
        )
    integer = read_rows(folder / "integer_paths.csv")
    for name in ("p345k", "oneMiB", "largeSlot", "d1024", "d2048"):
        rows = []
        for x in integer:
            if x["tier"] != name:
                continue
            rows.append(
                [
                    x["mode"],
                    x["variant"],
                    fmt(x["ppl"], 3),
                    f"{x['ppl_change'] * 100:+.2f}%",
                    fmt(x["prefill_tps"], 0),
                    ratio(x["prefill_ratio"]),
                    fmt(x["decode_tps"], 0),
                    ratio(x["decode_ratio"]),
                ]
            )
        if rows:
            group["arithmetic_" + name] = table(
                ["格式", "路径", "PPL", "PPL 变化", "整段 / 秒", "整段比", "逐字 / 秒", "逐字比"], rows
            )
    bd = read_rows(folder / "resample_1024.csv")
    bd2 = read_rows(folder / "resample_4096.csv")
    if bd and bd2:
        rows = []
        for k, v in (
            ("width", 64),
            ("width", 1024),
            ("width", 2048),
            ("slot", 256 << 10),
            ("slot", 1 << 20),
            ("slot", 8 << 20),
            ("slot", 32 << 20),
        ):
            if (k, v, "T3") not in summary:
                continue
            for m in ("FP16", "INT4"):
                c = ratios[k, v, m]
                blocks = []
                for items in (bd, bd2):
                    r = next(
                        x
                        for x in items
                        if (x["kind"], x["level"], x["baseline"], x["split"]) == (k, v, m, "test")
                    )
                    blocks.append(ci(r["low"], r["high"]))
                rows.append(
                    [
                        f"d={v}" if k == "width" else cap(v),
                        m,
                        f"{c['bpc_diff']:+.4f}",
                        ci(c["bpc_lo"], c["bpc_hi"]),
                        *blocks,
                    ]
                )
        group["uncertainty"] = table(
            ["档位", "参照", "平均 BPC 差", "配对 t 区间", "1,024 字符重采样", "4,096 字符重采样"], rows
        )
    return group


def compile_text(source, folder=ROOT / "tables"):
    import re

    groups = build(folder)

    def apply(match):
        return groups[match.group(1)]

    return re.sub(r"\{\{([a-zA-Z0-9_]+)\}\}", apply, source)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    if a.preview:
        folder = ROOT / "preview"
        blocks = build(folder)
        (folder / "draft.md").write_text(
            "\n\n".join(f"## {k}\n\n{v}" for k, v in blocks.items()), "utf8"
        )
        print(len(blocks), "preview tables")
    else:
        text = compile_text((ROOT / "report.in.md").read_text("utf8"))
        (ROOT / "TritLab-Scale-Report.md").write_text(text, "utf8")
        print(len(text), "report characters")
