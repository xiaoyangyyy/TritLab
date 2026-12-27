"""Second pass. Cross-check exported summary, contrasts, memory, slots and arithmetic controls."""

import math
import tempfile
from pathlib import Path
from statistics import mean, median

import numpy as np

from analyze import aggregate
from arithmetic import VARIANTS, tasks
from arithmetic import summarize as arithmetic
from audit import demand, near, strict_json
from bounded import choose, qualify
from build_app import memory_data, read_rows
from efficiency import compare as efficiency
from examples import check_slot
from replay_blocks import check_results
from sensitivity import tables as rate_tables
from spec import CAPS, MODES, ROOT, SEEDS, WIDTHS, fit_width, params


def verify_controls(indexed):
    for tier, d, m in tasks():
        row = indexed[d, m, 101]
        check = strict_json(ROOT / "arithmetic" / (row["id"] + ".json"))
        demand(check["file_bytes"] == row["bytes"] and check["tier"] == tier, "supplement shape")
        demand(check["identical"] == (check["sha"] == row["model_sha256"]), "snapshot identity")
        demand(set(check["paths"]) == set(VARIANTS[m]), "arithmetic variants")
        if check["identical"]:
            for name in ("test", "dickens"):
                near(check["paths"]["main"]["scores"][name]["nll"], row["score"][name]["nll"], 2e-6)
        for v, measurement in check["paths"].items():
            for z in measurement["scores"].values():
                demand(z["n"] == 111488 and 0 <= z["acc"] <= 1, "bad score sample")
                near(math.exp(z["nll"]), z["ppl"])
                near(z["nll"] / math.log(2), z["bpc"])
            demand(len(measurement["times"]) == 4, "control rounds")
            for times in measurement["times"]:
                for ph in ("prefill", "decode"):
                    tab = times[ph]
                    demand(len(tab["ms"]) == 7 and min(tab["ms"]) > 0, "control timing")
                    near(tab["tok_s"], 1000 * tab["tokens_per_repeat"] / median(tab["ms"]))
                    if v == "main":
                        demand(tab["arena"] == row["infer"][ph]["arena"], "control working set")
    tests = strict_json(ROOT / "checks" / "integer.json")
    demand(
        len(tests) == 80 and all(row["exact_accumulators"] == row["n"] * row["rows"] for row in tests),
        "integer unit checks",
    )
    browser = strict_json(ROOT / "checks" / "browser.json")
    demand(len(browser) == 50 and max(r["tv"] for r in browser) < 0.003, "browser replay")
    cpu = strict_json(ROOT / "checks" / "cpu_replay.json")
    demand(len(cpu) == 10 and max(r["nll_gap"] for r in cpu) < 0.0002, "CPU replay")
    for r in cpu:
        chk = strict_json(ROOT / "runs" / (r["id"] + ".json"))["score"]["test"]
        match(r["gpu"], chk)
        near(r["nll_gap"], abs(chk["nll"] - r["cpu"]["nll"]))
        near(r["acc_gap"], abs(chk["acc"] - r["cpu"]["acc"]))


def match(actual, expected, tol=2e-9):
    if isinstance(expected, dict):
        demand(set(actual) == set(expected), "fields differ")
        for k, v in expected.items():
            match(actual[k], v, tol)
    elif isinstance(expected, list):
        demand(len(actual) == len(expected), "row count")
        for x, y in zip(actual, expected):
            match(x, y, tol)
    elif expected is None:
        demand(actual is None, "missing value")
    elif isinstance(expected, str):
        demand(str(actual) == expected, f"string mismatch {actual!r} {expected!r}")
    else:
        near(actual, expected, tol)


def verify():
    root = ROOT / "tables"
    check_results(strict_json(ROOT / "checks" / "stream_replay.json"), ROOT / "runs")
    raw = [strict_json(p) for p in sorted((ROOT / "runs").glob("d*-*.json"))]
    assert len(raw) == 564
    data = strict_json(root / "results.json")
    indexed = {(q["d"], q["mode"], q["seed"]): q for q in raw}
    verify_controls(indexed)
    repeated = aggregate(indexed)
    for name, expected in repeated.items():
        match(data[name], expected)
        match(read_rows(root / (name + ".csv")), expected)
    for row in data["summary"]:
        data_rows = [r for r in raw if (r["d"], r["mode"]) == (row["d"], row["mode"])]
        demand(sorted(r["seed"] for r in data_rows) == list(SEEDS), "unmatched seed")
        near(row["ppl"], math.exp(mean(math.log(x["score"]["test"]["ppl"]) for x in data_rows)))
        near(row["ood_ppl"], math.exp(mean(math.log(x["score"]["dickens"]["ppl"]) for x in data_rows)))
        near(
            row["train_tps"],
            median(
                (r["steps"] - 10) * 1024 * 1000 / sum(x["ms"] for x in r["train"]["trace"])
                for r in data_rows
            ),
        )
        for phase in ("prefill", "decode"):
            near(
                row[phase + "_tps"],
                median(
                    1000 * q["tokens_per_repeat"] / median(q["ms"])
                    for q in [r["infer"][phase] for r in data_rows]
                ),
            )
    for row in data["paired"]:
        kind, level, b = row["kind"], row["level"], row["baseline"]

        def d(m, k=kind, v=level):
            return v if k == "width" else fit_width(v, m)

        diff = np.array(
            [
                indexed[d("T3"), "T3", s]["score"]["test"]["bpc"]
                - indexed[d(b), b, s]["score"]["test"]["bpc"]
                for s in SEEDS
            ]
        )
        near(row["bpc_diff"], float(diff.mean()))
        near(row["bpc_hi"], float(diff.mean() + 2.570581836 * diff.std(ddof=1) / math.sqrt(6)))
        omission = (diff.sum() - diff) / (len(diff) - 1)
        near(row["bpc_loo_min"], float(omission.min()))
        near(row["bpc_loo_max"], float(omission.max()))
        for phase in ("train", "prefill", "decode"):

            def throughput(r, phase=phase):
                return r["train"]["train_tok_s"] if phase == "train" else r["infer"][phase]["tok_s"]

            logs = np.log(
                [throughput(indexed[d("T3"), "T3", s]) / throughput(indexed[d(b), b, s]) for s in SEEDS]
            )
            h = 2.570581836 * logs.std(ddof=1) / math.sqrt(6)
            near(row[phase + "_tps_paired_geomean"], math.exp(logs.mean()))
            near(row[phase + "_tps_paired_hi"], math.exp(logs.mean() + h))
            near(row[phase + "_tps_paired_lo"], math.exp(logs.mean() - h))
    for row in data["trends"]:
        if row["metric"] != "bpc":
            continue
        k = row["kind"]
        levels = WIDTHS if k == "width" else CAPS
        pts = np.array([math.log2(params(d) if k == "width" else d) for d in levels])
        data_diffs = [
            r["bpc_diff"] for r in data["paired"] if r["kind"] == k and r["baseline"] == row["baseline"]
        ]
        near(float(np.polyfit(pts, data_diffs, 1)[0]), row["slope"])
    for m in MODES:
        check_slot(ROOT / "examples" / "1MiB" / (m + ".slot"), m)
    for key in (1024, 4096):
        values = read_rows(root / f"resample_{key}.csv")
        demand(len(values) == 152, "bootstrap rows")
        for row in values:
            a = next(
                x
                for x in data["paired"]
                if (x["kind"], x["level"], x["baseline"]) == (row["kind"], row["level"], row["baseline"])
            )
            near(row["mean"], a["bpc_diff" if row["split"] == "test" else "ood_bpc_diff"])
            demand(row["low"] <= row["high"] and row["reps"] == 4096, "bootstrap bounds")
    results, detail = choose(indexed)
    report, timings = efficiency(indexed)
    match(read_rows(root / "efficiency.csv"), report)
    match(read_rows(root / "efficiency_choices.csv"), timings)
    for choice in timings:
        if choice["chosen_s"] is not None:
            demand(choice["chosen_s"] <= choice["time_cap_s"] + 1e-9, "time cap")
            demand(choice["chosen_step"] <= choice["last_step"], "lookahead")
    match(read_rows(root / "bounded.csv"), results)
    match(read_rows(root / "bounded_choices.csv"), detail)
    goals, attempts = qualify(indexed)
    match(read_rows(root / "targets.csv"), goals)
    match(read_rows(root / "target_choices.csv"), attempts)
    for attempt in attempts:
        possible = [indexed[d, attempt["mode"], attempt["seed"]] for d in WIDTHS]
        feasible = [
            p
            for p in possible
            if math.exp(min(step["val"] for step in p["train"]["trace"])) <= attempt["target"]
        ]
        picked = min(feasible, key=lambda x: x["bytes"]) if feasible else {}
        demand(picked.get("id") == attempt["id"], "validation target selection")
        demand(
            attempt["tried"] == (WIDTHS.index(picked["d"]) + 1 if picked else len(WIDTHS)),
            "search effort",
        )
    mem = memory_data(ROOT / "memory", data["summary"])
    match(read_rows(root / "process_memory.csv"), mem)
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        work = Path(td)
        rates, obs, choice = rate_tables(SEEDS, work)
        match(read_rows(root / "lr_pairs.csv"), read_rows(work / "lr_pairs.csv"))
        for pair in read_rows(root / "lr_pairs.csv"):
            if pair["rate"] != 1:
                continue
            p = next(
                x for x in data["paired"] if all(pair[k] == x[k] for k in ("kind", "level", "baseline"))
            )
            near(pair["bpc_diff"], p["bpc_diff"])
            near(pair["ood_bpc_diff"], p["ood_bpc_diff"])
        for k, rows in [("lr_sensitivity", rates), ("lr_raw", obs), ("lr_selected", choice)]:
            match(read_rows(root / (k + ".csv")), rows)
        alg = arithmetic(ROOT / "arithmetic", work)
        match(read_rows(root / "integer_paths.csv"), alg)
    print(
        "Tables, model slots, paired differences, resampling, process-memory counters, rate and arithmetic controls verified."
    )


if __name__ == "__main__":
    verify()
