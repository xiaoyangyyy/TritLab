"""Fixed, paired learning-rate sensitivity. No hyperparameter selection on test results."""

import argparse
import gc
import math
import random
import shutil
import statistics as st

from analyze import ci, save_csv
from audit import records
from gpu import GPU, HostPressure, commit_mib
from prepare_data import dickens
from spec import BATCH, MODES, ROOT, SEEDS, STEPS, corpus, fit_width, peak_lr
from sweep import desired
from train import run, tag

D_CHECK = (192, 512, 1024, 2048)
B_CHECK = (1 << 20, 8 << 20)
RATES = (1.0, 0.5, 0.25)
DIRS = {1.0: "runs", 0.5: "lr_half", 0.25: "lr_quarter"}


def configurations_lr():
    return sorted(
        {(d, m) for d in D_CHECK for m in MODES} | {(fit_width(c, m), m) for c in B_CHECK for m in MODES}
    )


def jobs(seeds, part="all"):
    if part == "all":
        yield from jobs(seeds, "regular")
        yield from jobs(seeds, "large")
        return
    items = [(d, m) for d, m in configurations_lr() if (d == 2048) == (part == "large")]
    for s in seeds:
        pairs = [(d, m, s, r) for d, m in items for r in RATES[1:]]
        random.Random(9150 + s).shuffle(pairs)
        yield from pairs


def train_all(seeds, part="all", reserve=None):
    extra = {"dickens": dickens()}
    data = corpus()
    g = GPU()
    deferred = 0
    try:
        for d, m, s, r in jobs(seeds, part):
            dest = ROOT / DIRS[r]
            rid = tag(d, m, s)
            if (dest / (rid + ".json")).is_file():
                continue
            if not (ROOT / "runs" / (rid + ".json")).is_file():
                raise FileNotFoundError("missing original " + rid)
            margin = reserve if reserve is not None else (1200 if d >= 1536 else 610)
            if commit_mib() < desired(d, m, STEPS, BATCH, data) + margin:
                deferred += 1
                continue
            if shutil.disk_usage(ROOT).free < 400 << 20:
                return 12
            print("start", rid, r, "available", commit_mib(), flush=True)
            run(g, dest, d, m, s, lr_mul=r, keep=False, data=data, extra=extra, profile=False)
            gc.collect()
    except HostPressure as exc:
        print("Released training memory.", exc, flush=True)
        return 10
    finally:
        g.close()
    print("resource deferred", deferred, flush=True)
    return 10 if deferred else 0


def contrasts(raw, choices, seeds):
    items = {(x["d"], x["mode"], x["seed"], x["lr_mul"]): x for x in raw}
    items.update({(x["d"], x["mode"], x["seed"], "validation"): x for x in choices})
    result = []
    for kind, levels in (("width", D_CHECK), ("slot", B_CHECK)):
        for level in levels:
            widths = {m: level if kind == "width" else fit_width(level, m) for m in MODES}
            for m in MODES[:-1]:
                for key in (*RATES, "validation"):
                    pairs = [
                        (items[widths["T3"], "T3", s, key], items[widths[m], m, s, key]) for s in seeds
                    ]
                    row = dict(kind=kind, level=level, baseline=m, rate=key, n=len(pairs))
                    for metric in ("bpc", "ood_bpc"):
                        delta = [a[metric] - b[metric] for a, b in pairs]
                        mu, lo, hi = ci(delta)
                        row[metric + "_diff"] = mu
                        row[metric + "_lo"] = lo
                        row[metric + "_hi"] = hi
                        row[metric + "_wins"] = sum(x < 0 for x in delta)
                    row["ppl_change"] = 2 ** row["bpc_diff"] - 1
                    result.append(row)
    return result


def tables(seeds, output):
    rr = {rate: records(ROOT / DIRS[rate], partial=True, require_sweep=False)[0] for rate in RATES}
    summary = []
    choices = []
    raw = []
    for d, m in configurations_lr():
        groups = []
        for r in RATES:
            group = []
            for seed in seeds:
                a = rr[r][d, m, seed]
                b = rr[1.0][d, m, seed]
                if a["lr_mul"] != r or a["steps"] != STEPS or a["batch"] != BATCH:
                    raise ValueError("bad schedule")
                for k in ("order", "init", "training_data"):
                    if a["train"]["ids"][k] != b["train"]["ids"][k]:
                        raise ValueError("unpaired")
                row = dict(
                    d=d,
                    mode=m,
                    seed=seed,
                    lr_mul=r,
                    lr=peak_lr(d) * r,
                    step=a["train"]["best_step"],
                    val=a["train"]["best_val"] / math.log(2),
                    bpc=a["score"]["test"]["bpc"],
                    ppl=a["score"]["test"]["ppl"],
                    ood_bpc=a["score"]["dickens"]["bpc"],
                    clip=a["train"]["clipped_fraction"],
                )
                raw.append(row)
                group.append(row)
            groups.append(group)
        selected = [min(reps, key=lambda q: q["val"]) for reps in zip(*groups)]
        choices.extend(selected)
        for key, group in list(zip(RATES, groups)) + [("validation", selected)]:

            def avg(name, group=group):
                return st.fmean(x[name] for x in group)

            change, lo, hi = ci([a["bpc"] - b["bpc"] for a, b in zip(group, groups[0])])
            summary.append(
                dict(
                    d=d,
                    mode=m,
                    rate=key,
                    n=len(group),
                    bpc=avg("bpc"),
                    ppl=2 ** avg("bpc"),
                    val_ppl=2 ** avg("val"),
                    ood_ppl=2 ** avg("ood_bpc"),
                    clip=avg("clip"),
                    change=change,
                    lo=lo,
                    hi=hi,
                    count_base=sum(x["lr_mul"] == 1 for x in group),
                    count_half=sum(x["lr_mul"] == 0.5 for x in group),
                    count_quarter=sum(x["lr_mul"] == 0.25 for x in group),
                )
            )
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "lr_sensitivity.csv", summary)
    save_csv(output / "lr_raw.csv", raw)
    save_csv(output / "lr_selected.csv", choices)
    save_csv(output / "lr_pairs.csv", contrasts(raw, choices, seeds))
    return summary, raw, choices


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--train", action="store_true")
    p.add_argument("--reserve", type=int)
    p.add_argument("--part", choices=("regular", "large", "all"), default="all")
    a = p.parse_args()
    if a.train:
        raise SystemExit(train_all(a.seeds, a.part, a.reserve))
    tables(a.seeds, ROOT / "tables")
