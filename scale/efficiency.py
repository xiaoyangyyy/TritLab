"""Exploratory comparisons over validation curves, using only observed checkpoints.
The active wall clock includes graph capture and ten setup updates. No interpolation
or data-dependent extrapolation beyond a trained model's last step is permitted."""

import argparse
import math
from statistics import fmean, median

from analyze import ci, save_csv
from audit import records
from spec import CAPS, MODES, ROOT, SEEDS, WIDTHS, fit_width


def mark(r, limit):
    t = r["train"]
    wall = t["setup_10_s"]
    steps = []
    for q in t["trace"]:
        wall += q["wall_ms"] / 1000
        if wall <= limit + 1e-9:
            steps.append((q["step"], wall, q["val"] / math.log(2)))
    c = min(steps, key=lambda item: item[2]) if steps else (None, None, None)
    return dict(
        id=r["id"],
        d=r["d"],
        mode=r["mode"],
        seed=r["seed"],
        time_cap_s=limit,
        active_s=wall,
        completed_checks=len(steps),
        last_step=steps[-1][0] if steps else None,
        chosen_step=c[0],
        chosen_s=c[1],
        chosen_val_bpc=c[2],
        trajectory_bpc=fmean(q["val"] for q in t["trace"]) / math.log(2),
        last_val_bpc=t["trace"][-1]["val"] / math.log(2),
    )


def total(r):
    return r["train"]["setup_10_s"] + sum(q["wall_ms"] / 1000 for q in r["train"]["trace"])


def compare(records, seeds=SEEDS, widths=WIDTHS, caps=CAPS):
    report = []
    raw = []
    for kind, levels in [("width", widths), ("slot", caps)]:
        for level in levels:
            runs = {
                m: [records[level if kind == "width" else fit_width(level, m), m, s] for s in seeds]
                for m in MODES
            }
            limit = min(total(r) for group in runs.values() for r in group)
            choices = {m: [mark(r, limit) for r in runs[m]] for m in MODES}
            for m in MODES:
                rows = choices[m]
                raw.extend(dict(kind=kind, level=level, **r) for r in rows)
                hit = [r for r in rows if r["completed_checks"] > 0]
                complete = len(hit) == len(seeds)
                other = choices["T3"]
                ok = complete and all(r["completed_checks"] for r in other)
                avg = fmean(r["chosen_val_bpc"] for r in hit) if complete else None
                diff, lo, hi = ci(
                    [a["chosen_val_bpc"] - b["chosen_val_bpc"] for a, b in zip(other, rows)]
                    if ok
                    else []
                )
                gap, a0, a1 = ci(
                    [a["trajectory_bpc"] - b["trajectory_bpc"] for a, b in zip(other, rows)]
                )
                trajectory = fmean(q["trajectory_bpc"] for q in rows)
                report.append(
                    dict(
                        kind=kind,
                        level=level,
                        d=rows[0]["d"],
                        mode=m,
                        n=len(rows),
                        time_cap_s=limit,
                        reached=len(hit),
                        last_step=median(r["last_step"] for r in rows) if complete else None,
                        chosen_step=median(r["chosen_step"] for r in rows) if complete else None,
                        val_bpc=avg,
                        val_ppl=2**avg if complete else None,
                        time_diff=diff,
                        time_lo=lo,
                        time_hi=hi,
                        trajectory_bpc=trajectory,
                        trajectory_ppl=2**trajectory,
                        trajectory_diff=gap,
                        trajectory_lo=a0,
                        trajectory_hi=a1,
                        active_s=median(r["active_s"] for r in rows),
                    )
                )
    return report, raw


def write(folder, data, seeds=SEEDS, widths=WIDTHS, caps=CAPS):
    report, raw = compare(data, seeds, widths, caps)
    save_csv(folder / "efficiency.csv", report)
    save_csv(folder / "efficiency_choices.csv", raw)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    a = p.parse_args()
    data, _ = records(ROOT / "runs", partial=len(a.seeds) < len(SEEDS))
    folder = ROOT / ("tables" if a.seeds == SEEDS else "preview")
    folder.mkdir(exist_ok=True)
    widths = [d for d in WIDTHS if all((d, m, s) in data for m in MODES for s in a.seeds)]
    caps = [c for c in CAPS if all((fit_width(c, m), m, s) in data for m in MODES for s in a.seeds)]
    print("Learning comparisons", len(write(folder, data, a.seeds, widths, caps)))
