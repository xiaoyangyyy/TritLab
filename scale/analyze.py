"""Compute paired, seed-level estimates. No dependency on SciPy, pandas or a GPU."""

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

from audit import audit, records
from spec import CAPS, MODES, PRIMARY_CAPS, PRIMARY_WIDTHS, ROOT, SEEDS, WIDTHS, T, fit_width, params

# Two-sided 0.975 Student quantiles indexed by degrees of freedom.
TC = (
    0.0,
    12.706204736,
    4.302652730,
    3.182446305,
    2.776445105,
    2.570581836,
    2.446911851,
    2.364624252,
    2.306004135,
    2.262157163,
    2.228138852,
    2.200985160,
    2.178812830,
)
MEAN = st.fmean
MED = st.median
LN2 = math.log(2)
THRESHOLDS = (8.0, 7.0, 6.5)


def ci(sample):
    n = len(sample)
    if not n:
        return (None, None, None)
    mu = MEAN(sample)
    if n == 1:
        return (mu, None, None)
    h = st.stdev(sample) * TC[n - 1] / math.sqrt(n)
    return mu, mu - h, mu + h


def slope(xs, ys):
    xm, ym = MEAN(xs), MEAN(ys)
    return sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sum((x - xm) ** 2 for x in xs)


def first_hit(r, ppl):
    t = 0.0
    for p in r["train"]["trace"]:
        t += p["ms"] / 1000
        if p["val"] <= math.log(ppl):
            return p["step"], t
    return None, None


def flatten(r):
    t = r["train"]
    i = r["infer"]
    f = i["prefill"]
    v = i["decode"]
    d = r["d"]
    a = r["score"]["test"]
    b = r["score"]["dickens"]
    rec = dict(
        id=r["id"],
        seed=r["seed"],
        mode=r["mode"],
        d=d,
        params=r["params"],
        bytes=r["bytes"],
        bits=8 * r["bytes"] / r["params"],
        tokens=r["tokens"],
        train_tps=t["train_tok_s"],
        train_wall_tps=t["train_wall_tok_s"],
        train_s=t["train_full_s"],
        steady_s=t["steady_ms"] / 1000,
        train_mem=t["memory"]["arena"],
        prefill_tps=f["tok_s"],
        prefill_wall_tps=f["wall_tok_s"],
        prefill_mem=f["arena"],
        decode_tps=v["tok_s"],
        decode_wall_tps=v["wall_tok_s"],
        decode_mem=v["arena"],
        decode_us=v["us_per_token"],
        resident=v["resident"],
        bpc=a["bpc"],
        ppl=a["ppl"],
        acc=a["acc"],
        ood_bpc=b["bpc"],
        ood_ppl=b["ppl"],
        ood_acc=b["acc"],
        best_val_bpc=t["best_val"] / LN2,
        best_step=t["best_step"],
        final_train_bpc=t["final_train"] / LN2,
        final_val_bpc=t["last_val"] / LN2,
        zero_rate=t["zero_weights"] / (36 * d * d),
        kv_mean_tv=i["kv_check"]["mean_tv"],
        kv_agree=i["kv_check"]["agree"],
        reload_gap=r["reload_gap"],
        clip=t["clipped_fraction"],
        temperature_before=r["before"].get("temperature.gpu"),
        temperature_after=r["after"].get("temperature.gpu"),
        thermal_pause_s=sum(p["pause"] for p in t["thermal"]),
        model_sha256=r["model_sha256"],
    )
    for p in THRESHOLDS:
        k = str(int(p * 10))
        hit, secs = first_hit(r, p)
        rec["steps_ppl" + k] = hit
        rec["steady_s_ppl" + k] = secs
    return rec


def trace_summary(rr):
    times = [0.0] * len(rr)
    out = []
    for pts in zip(*(r["train"]["trace"] for r in rr)):
        times = [t + x["ms"] / 1000 for t, x in zip(times, pts)]
        v = [x["val"] / LN2 for x in pts]
        mu, lo, hi = ci(v)
        out.append(
            dict(
                step=pts[0]["step"],
                tokens=rr[0]["batch"] * T * pts[0]["step"],
                steady_s=MED(times),
                val_bpc=mu,
                low=lo,
                high=hi,
                val_ppl=2**mu,
                train_bpc=MEAN(p["train"] for p in pts) / LN2,
                val_acc=MEAN(p["acc"] for p in pts),
            )
        )
    return out


def summary(kind, level, m, rr, flat):
    a = [flat[r["id"]] for r in rr]
    info = dict(kind=kind, level=level, mode=m, n=len(a))
    for key in (
        "d",
        "params",
        "bytes",
        "resident",
        "train_mem",
        "prefill_mem",
        "decode_mem",
        "tokens",
        "bits",
    ):
        vals = {q[key] for q in a}
        if len(vals) != 1:
            raise ValueError(f"nonunique {key} @ {kind, level, m}")
        info[key] = vals.pop()
    info["occupancy"] = info["bytes"] / level if kind == "slot" else None
    for key in (
        "bpc",
        "acc",
        "ood_bpc",
        "ood_acc",
        "final_val_bpc",
        "final_train_bpc",
        "best_val_bpc",
        "zero_rate",
        "clip",
        "kv_mean_tv",
        "kv_agree",
    ):
        mu, lo, hi = ci([q[key] for q in a])
        info[key] = mu
        if key in ("bpc", "ood_bpc", "acc", "ood_acc"):
            info[key + "_low"] = lo
            info[key + "_high"] = hi
    info["ppl"] = 2 ** info["bpc"]
    info["ood_ppl"] = 2 ** info["ood_bpc"]
    info["ppl_min"] = min(q["ppl"] for q in a)
    info["ppl_max"] = max(q["ppl"] for q in a)
    info["bpc_sd"] = st.stdev(q["bpc"] for q in a) if len(a) > 1 else None
    for key in (
        "train_tps",
        "train_wall_tps",
        "train_s",
        "steady_s",
        "prefill_tps",
        "prefill_wall_tps",
        "decode_tps",
        "decode_wall_tps",
        "decode_us",
        "best_step",
    ):
        v = [q[key] for q in a]
        info[key] = MED(v)
        if key in ("train_tps", "prefill_tps", "decode_tps"):
            info[key + "_min"] = min(v)
            info[key + "_max"] = max(v)
    for p in THRESHOLDS:
        k = str(int(p * 10))
        hits = [q for q in a if q["steps_ppl" + k] is not None]
        info["hits" + k] = len(hits)
        info["steps" + k] = MED(q["steps_ppl" + k] for q in hits) if hits else None
        info["seconds" + k] = MED(q["steady_s_ppl" + k] for q in hits) if hits else None
    return info


def pairs(kind, level, m, rows, flat, base, ternary, seeds):
    r0 = rows[: len(seeds)]
    r1 = rows[len(seeds) :]
    line = dict(kind=kind, level=level, baseline=m, n=len(seeds))
    for name in ("bpc", "ood_bpc", "acc", "ood_acc"):
        delta = [flat[b["id"]][name] - flat[a["id"]][name] for a, b in zip(r0, r1)]
        mu, lo, hi = ci(delta)
        line[name + "_diff"] = mu
        line[name + "_lo"] = lo
        line[name + "_hi"] = hi
        line[name + "_wins"] = sum(v < 0 if "bpc" in name else v > 0 for v in delta)
        if name in ("bpc", "ood_bpc"):
            # Inspect sensitivity to any one training seed without changing the main estimate.
            omitted = (
                [MEAN(delta[:i] + delta[i + 1 :]) for i in range(len(delta))] if len(delta) > 1 else []
            )
            line[name + "_loo_min"] = min(omitted, default=None)
            line[name + "_loo_max"] = max(omitted, default=None)
    line["ppl_change"] = 2 ** line["bpc_diff"] - 1
    line["params_ratio"] = ternary["params"] / base["params"]
    for key in ("bytes", "resident", "train_mem", "prefill_mem", "decode_mem"):
        line[key + "_saving_factor"] = base[key] / ternary[key]
    for key in ("train_tps", "prefill_tps", "decode_tps"):
        line[key + "_ratio"] = ternary[key] / base[key]
        ratios = [flat[b["id"]][key] / flat[a["id"]][key] for a, b in zip(r0, r1)]
        line[key + "_paired_median"] = MED(ratios)
        line[key + "_wins"] = sum(x > 1 for x in ratios)
        location, left, right = ci([math.log2(x) for x in ratios])
        line[key + "_paired_geomean"] = 2**location
        line[key + "_paired_lo"] = 2**left if left is not None else None
        line[key + "_paired_hi"] = 2**right if right is not None else None
    return line


def trends(kind, levels, mode, fetch, flat, seeds):
    x = [math.log2(params(lv) if kind == "width" else lv) for lv in levels]
    ans = []
    for key in (
        "bpc",
        "ood_bpc",
        "acc",
        "train_tps",
        "prefill_tps",
        "decode_tps",
        "bytes",
        "train_mem",
        "prefill_mem",
        "decode_mem",
    ):

        def delta(level, seed, key=key):
            a = flat[fetch(kind, level, mode, seed)["id"]][key]
            b = flat[fetch(kind, level, "T3", seed)["id"]][key]
            if key in ("bpc", "ood_bpc", "acc"):
                return b - a
            if key.endswith("tps"):
                return math.log2(b / a)
            return math.log2(a / b)

        lines = [[delta(lv, s) for lv in levels] for s in seeds]
        slopes = [slope(x, ys) for ys in lines]
        end = [ys[-1] - ys[0] for ys in lines]
        mu, lo, hi = ci(slopes)
        drift, left, right = ci(end)
        means = list(map(MEAN, zip(*lines)))
        favorable = -1 if key in ("bpc", "ood_bpc") else 1
        ans.append(
            dict(
                kind=kind,
                baseline=mode,
                metric=key,
                n=len(seeds),
                levels=len(levels),
                units="difference" if key in ("bpc", "ood_bpc", "acc") else "log2_gain",
                start=means[0],
                end=means[-1],
                slope=mu,
                slope_low=lo,
                slope_high=hi,
                favorable_seeds=sum(v * favorable > 0 for v in slopes),
                favorable_steps=sum((b - a) * favorable > 0 for a, b in zip(means, means[1:])),
                change=drift,
                change_low=left,
                change_high=right,
            )
        )
    return ans


def aggregate(rows, seeds=SEEDS, widths=WIDTHS, caps=CAPS):
    flat = {r["id"]: flatten(r) for r in rows.values()}

    def fetch(kind, level, m, s):
        return rows[(level if kind == "width" else fit_width(level, m), m, s)]

    summaries = []
    paired = []
    curves = []
    slopes = []
    for kind, levels in [("width", widths), ("slot", caps)]:
        for level in levels:
            sets = {m: [fetch(kind, level, m, s) for s in seeds] for m in MODES}
            scores = {}
            for m, rr in sets.items():
                scores[m] = summary(kind, level, m, rr, flat)
                summaries.append(scores[m])
                curves.extend(dict(kind=kind, level=level, mode=m, **c) for c in trace_summary(rr))
            for m in MODES[:-1]:
                paired.append(
                    pairs(kind, level, m, sets[m] + sets["T3"], flat, scores[m], scores["T3"], seeds)
                )
        if len(levels) > 1:
            for m in MODES[:-1]:
                slopes.extend(trends(kind, levels, m, fetch, flat, seeds))
    first = []
    for kind, levels, shown in [("width", PRIMARY_WIDTHS, widths), ("slot", PRIMARY_CAPS, caps)]:
        if all(lv in shown for lv in levels):
            for m in MODES[:-1]:
                first.extend(trends(kind, levels, m, fetch, flat, seeds))
    return dict(
        summary=summaries,
        paired=paired,
        curves=curves,
        trends=slopes,
        primary_trends=first,
        individual=list(flat.values()),
    )


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_tables(out, tables, info):
    out.mkdir(parents=True, exist_ok=True)
    for k, rows in tables.items():
        save_csv(out / (k + ".csv"), rows)
    (out / "results.json").write_text(
        json.dumps(
            dict(info=info, **tables), ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ),
        encoding="utf8",
    )
    (out / "audit.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "tables")
    p.add_argument("--full-init", action="store_true")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    a = p.parse_args()
    rr, k = records(a.folder, a.full_init, a.partial)
    widths, caps = WIDTHS, CAPS
    if a.partial:
        widths = [d for d in WIDTHS if all((d, m, s) in rr for m in MODES for s in a.seeds)]
        caps = [b for b in CAPS if all((fit_width(b, m), m, s) in rr for m in MODES for s in a.seeds)]
        if a.out == ROOT / "tables":
            a.out = ROOT / "preview"
    tables = aggregate(rr, a.seeds, widths, caps)
    info = audit(rr, k)
    save_tables(a.out, tables, info)
    print(info)
    print("Widths", widths, "fixed capacities", caps)
