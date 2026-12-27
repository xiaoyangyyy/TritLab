"""Validation-only model choice across the same set of lower capacity tiers.
Reuse recorded checkpoints. The experiment granting search is distinct from widest-fit."""

import math
import statistics as st
from collections import Counter

from analyze import ci, flatten, save_csv
from spec import CAPS, MODES, ROOT, SEEDS, WIDTHS, fit_width

TARGETS = (7, 6.5, 6, 5.5, 5.25)


def first_qualified(candidates, target):
    """Scan an ordered width grid. Neither the test split nor the speed affects selection."""
    limit = math.log(target)
    for i, candidate in enumerate(candidates, 1):
        if candidate["train"]["best_val"] <= limit:
            return candidate, i
    return None, len(candidates)


def qualify(rows, widths=WIDTHS, seeds=SEEDS, targets=TARGETS):
    if not widths or list(widths) != sorted(set(widths)):
        raise ValueError("widths must be strictly increasing")
    totals = []
    records = []
    for goal in targets:
        for mode in MODES:
            trials = []
            for s in seeds:
                pool = [rows[d, mode, s] for d in widths]
                win, cost = first_qualified(pool, goal)
                rec = dict(
                    target=goal,
                    mode=mode,
                    seed=s,
                    qualified=int(win is not None),
                    tried=cost,
                    search_tokens=sum(p["tokens"] for p in pool[:cost]),
                )
                picked = flatten(win) if win is not None else {}
                for key in (
                    "id",
                    "d",
                    "params",
                    "bytes",
                    "best_val_bpc",
                    "bpc",
                    "ppl",
                    "ood_bpc",
                    "train_tps",
                    "prefill_tps",
                    "decode_tps",
                    "train_mem",
                    "decode_mem",
                ):
                    rec[key] = picked.get(key)
                trials.append(rec)
                records.append(rec)
            qualified = [x for x in trials if x["qualified"]]
            counts = Counter(x["d"] for x in qualified)
            row = dict(
                target=goal,
                mode=mode,
                n=len(trials),
                options=len(widths),
                hits=len(qualified),
                widths=" / ".join(f"{d}×{counts[d]}" for d in sorted(counts)) or None,
                mean_tried=st.fmean(x["tried"] for x in trials),
                mean_search_tokens=st.fmean(x["search_tokens"] for x in trials),
            )
            for dest, key in (("val_ppl", "best_val_bpc"), ("ppl", "bpc"), ("ood_ppl", "ood_bpc")):
                row[dest] = 2 ** st.fmean(x[key] for x in qualified) if qualified else None
            for key in (
                "bytes",
                "params",
                "train_tps",
                "prefill_tps",
                "decode_tps",
                "train_mem",
                "decode_mem",
            ):
                row[key] = st.median(x[key] for x in qualified) if qualified else None
            totals.append(row)
    return totals, records


def write_targets(folder, rows, widths=WIDTHS, seeds=SEEDS):
    totals, records = qualify(rows, widths, seeds)
    save_csv(folder / "targets.csv", totals)
    save_csv(folder / "target_choices.csv", records)


def choose(rows, caps=CAPS, seeds=SEEDS):
    detail = []
    table = []
    for i, cap in enumerate(caps):
        chosen = {}
        for mode in MODES:
            picks = []
            for s in seeds:
                choices = [(c, rows[fit_width(c, mode), mode, s]) for c in caps[: i + 1]]
                use, win = min(choices, key=lambda x: (x[1]["train"]["best_val"], x[0]))
                widest = choices[-1][1]
                a = flatten(win)
                rec = dict(
                    cap=cap,
                    mode=mode,
                    seed=s,
                    options=i + 1,
                    chosen=use,
                    d=win["d"],
                    id=win["id"],
                    bytes=win["bytes"],
                    params=win["params"],
                    occ=win["bytes"] / cap,
                    valid_bpc=a["best_val_bpc"],
                    bpc=a["bpc"],
                    ppl=a["ppl"],
                    ood_bpc=a["ood_bpc"],
                    acc=a["acc"],
                    train_tps=a["train_tps"],
                    decode_tps=a["decode_tps"],
                    train_mem=a["train_mem"],
                    decode_mem=a["decode_mem"],
                    widest_bpc=widest["score"]["test"]["bpc"],
                    trials_tokens=sum(q["tokens"] for _, q in choices),
                )
                picks.append(rec)
                detail.append(rec)
            chosen[mode] = picks
        for mode, picks in chosen.items():

            def avg(k, picks=picks):
                return st.fmean(x[k] for x in picks)

            def med(k, picks=picks):
                return st.median(x[k] for x in picks)

            diff, lo, hi = ci([t["bpc"] - b["bpc"] for t, b in zip(chosen["T3"], picks)])
            counts = Counter(p["d"] for p in picks)
            dist = " / ".join(f"{d}×{counts[d]}" for d in sorted(counts))
            table.append(
                dict(
                    cap=cap,
                    mode=mode,
                    seeds=len(picks),
                    options=i + 1,
                    widths=dist,
                    median_d=med("d"),
                    median_bytes=med("bytes"),
                    median_params=med("params"),
                    median_occ=med("occ"),
                    full_count=sum(p["chosen"] == cap for p in picks),
                    valid_bpc=avg("valid_bpc"),
                    bpc=avg("bpc"),
                    ppl=2 ** avg("bpc"),
                    ood_ppl=2 ** avg("ood_bpc"),
                    acc=avg("acc"),
                    widest_ppl=2 ** avg("widest_bpc"),
                    train_tps=med("train_tps"),
                    decode_tps=med("decode_tps"),
                    train_mem=med("train_mem"),
                    decode_mem=med("decode_mem"),
                    diff_bpc=diff,
                    low=lo,
                    high=hi,
                    search_tokens=picks[0]["trials_tokens"],
                )
            )
    return table, detail


if __name__ == "__main__":
    from audit import records

    rows, _ = records(ROOT / "runs")
    tables, detail = choose(rows)
    out = ROOT / "tables"
    out.mkdir(exist_ok=True)
    save_csv(out / "bounded.csv", tables)
    save_csv(out / "bounded_choices.csv", detail)
    write_targets(out, rows)
