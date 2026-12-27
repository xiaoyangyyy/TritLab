"""Recompute the published comparison from individual records without a GPU or external package."""

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODES = ("FP32", "FP16", "INT8", "INT4", "T3")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def same(x, y, what):
    require(math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-12), what)


def verify(root=ROOT):
    tab = root / "tables"
    doc = json.loads((tab / "results.json").read_bytes())
    info = json.loads((tab / "audit.json").read_bytes())
    rows = doc["individual"]
    require(len(rows) == info["verified_runs"], "training count")
    index = {(r["mode"], r["d"], r["seed"]): r for r in rows}
    require(len(index) == len(rows), "duplicate training run")
    with (tab / "individual.csv").open(encoding="utf-8-sig", newline="") as f:
        checks = list(csv.DictReader(f))
    require(len(checks) == len(rows), "CSV count")
    for item in checks:
        r = index[item["mode"], int(item["d"]), int(item["seed"])]
        for name in ("id", "model_sha256"):
            require(item[name] == r[name], name)
        for key in ("bpc", "ppl", "train_tps", "prefill_tps", "decode_tps", "bytes", "train_mem"):
            same(float(item[key]), r[key], key)
    seeds = info["data_seeds"]
    seen = set()
    groups = {}
    for field in doc["summary"]:
        m, d = field["mode"], field["d"]
        keys = [(m, d, seed) for seed in seeds]
        picked = [index[key] for key in keys]
        seen.update(keys)
        require(len(picked) == field["n"], "paired sample count")
        require(all(r["params"] == 36 * d * d + 143 * d for r in picked), "parameter count")
        for key in ("params", "train_mem", "decode_mem", "prefill_mem", "bytes", "tokens"):
            require({r[key] for r in picked} == {field[key]}, key)
        for key in ("train_tps", "prefill_tps", "decode_tps"):
            same(statistics.median(r[key] for r in picked), field[key], key)
        for k in ("", "ood_"):
            avg = statistics.fmean(r[k + "bpc"] for r in picked)
            same(2**avg, field[k + "ppl"], "geometric mean perplexity")
        tier = (field["kind"], field["level"])
        if tier[0] == "width":
            require(d == tier[1], "width constraint")
        else:
            require(field["bytes"] <= tier[1], "capacity constraint")
        groups.setdefault(tier, {})[m] = picked
    require(seen == set(index), "unpaired run")
    require(all(set(g) == set(MODES) for g in groups.values()), "incomplete comparison")
    require(len(doc["paired"]) == 4 * len(groups), "contrast count")
    for q in doc["paired"]:
        tier = groups[q["kind"], q["level"]]
        a, b = tier["T3"], tier[q["baseline"]]
        delta = [t["bpc"] - u["bpc"] for t, u in zip(a, b)]
        same(statistics.fmean(delta), q["bpc_diff"], "paired loss")
        require(sum(v < 0 for v in delta) == q["bpc_wins"], "paired wins")
    for m in MODES:
        file = root / "runs" / "weights" / f"d0096-{m}-101.tdl"
        require(hashlib.sha256(file.read_bytes()).hexdigest() == index[m, 96, 101]["model_sha256"], m)
        item = groups["slot", 1 << 20][m][0]
        slot = (root / "examples" / "1MiB" / (m + ".slot")).read_bytes()
        n = item["bytes"]
        require(len(slot) == 1 << 20 and not any(slot[n:]), "padding")
        require(hashlib.sha256(slot[:n]).hexdigest() == item["model_sha256"], "fixed slot")
    print(
        f"Snapshot verified: {len(rows)} runs, {len(groups)} tiers, {len(doc['paired'])} paired comparisons, 10 model files."
    )


if __name__ == "__main__":
    verify()
