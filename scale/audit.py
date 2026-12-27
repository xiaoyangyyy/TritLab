"""Recompute block scores and audit the matched design without CUDA or network access."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from codec import fields, parse, slot_digest
from prepare_data import IDS_SHA
from spec import (
    BATCH,
    CAPS,
    GRADSCALE,
    INTERVAL,
    QUANT,
    ROOT,
    SEEDS,
    STEPS,
    WORKSPACE,
    T,
    configurations,
    corpus,
    disk_bytes,
    fit_width,
    initial,
    params,
    samples,
    schedule,
    sha,
)


def demand(ok, why):
    if not ok:
        raise ValueError(why)


def near(a, b, tol=1e-10):
    demand(math.isclose(a, b, rel_tol=tol, abs_tol=tol), f"mismatch {a} vs {b}")


def strict_json(path):
    def reject(x):
        raise ValueError("invalid JSON constant " + x)

    return json.loads(path.read_text("utf8"), parse_constant=reject)


def run_id(d, m, s):
    return f"d{d:04d}-{m}-{s}"


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_record(folder, r, seq_sha, full_init, seen, require_sweep=True):
    rid = r["id"]
    d, m, s = r["d"], r["mode"], r["seed"]
    demand(rid == run_id(d, m, s), rid)
    steps, batch, interval = r["steps"], r["batch"], r["interval"]
    if require_sweep:
        demand((steps, batch, interval, r["lr_mul"]) == (STEPS, BATCH, INTERVAL, 1.0), "schedule")
        demand(s in SEEDS and (d, m) in configurations(), "design")
    demand(
        r["params"] == params(d) and r["bytes"] == disk_bytes(d, m) and r["tokens"] == steps * T * batch,
        "size",
    )
    expected_slots = [cap for cap in CAPS if fit_width(cap, m) == d]
    demand(sorted(int(x) for x in r["slots"]) == expected_slots, "missing budget digest")
    for cap in expected_slots:
        demand(r["bytes"] <= cap < disk_bytes(d + 8, m), "maximal width")
        demand(len(bytes.fromhex(r["slots"][str(cap)])) == 32, "slot digest length")
    t = r["train"]
    tr = t["trace"]
    demand(t["grad_scale"] == GRADSCALE, "gradient scale")
    mem = t["memory"]
    demand(mem["workspace"] == WORKSPACE and mem["parts"]["master"] == 4 * params(d), "memory")
    demand(
        sum(mem["parts"].values())
        <= mem["arena"]
        <= sum(mem["parts"].values()) + 255 * len(mem["parts"]),
        "arena",
    )
    expected = sorted(set(range(interval, steps + 1, interval)) | {steps})
    demand([pt["step"] for pt in tr] == expected, "checkpoints")
    best = min(tr, key=lambda x: x["val"])
    demand(best["step"] == t["best_step"] and best["val"] == t["best_val"], "selection")
    near(tr[-1]["val"], t["last_val"])
    near(abs(r["score"]["valid"]["nll"] - best["val"]), r["reload_gap"])
    demand(r["reload_gap"] <= 1e-5, "checkpoint reload")
    if m in QUANT:
        demand(0 <= t["zero_weights"] <= 36 * d * d, "zero fraction")
    else:
        demand(t["zero_weights"] == 0, "unquantized")
    for key, value in t["ids"].items():
        slot = {
            "init": (s, d),
            "order": (s, batch, steps),
            "training_data": (),
            "cfg": (d, steps, r["lr_mul"]),
        }[key]
        demand(seen.setdefault((key, slot), value) == value, "unpaired " + key)
    demand(t["ids"]["training_data"] == seq_sha["train"], "train SHA256")
    if full_init and ("initial", s, d) not in seen:
        digest = hashlib.sha256()
        for _key, a, _loc in initial(d, s):
            digest.update(a)
        demand(t["ids"]["init"] == digest.hexdigest(), "initializer")
        seen["initial", s, d] = True
    demand(sha(samples(s, 892315, steps, batch)) == t["ids"]["order"], "training order")
    demand(sha(schedule(d, steps, r["lr_mul"])) == t["ids"]["cfg"], "LR array")
    a = folder / (rid + ".npz")
    demand(file_digest(a) == r["archive_sha256"], "archive sha256")
    with np.load(a, allow_pickle=False) as v:
        history = v["train"]
        demand(history.shape == (steps, 2) and np.isfinite(history).all(), "train history")
        demand(history.min() >= 0 and sha(history) == t["history_sha256"], "history integrity")
        near(history[:, 1].max().item(), t["gradnorm_max"])
        near(float((history[:, 1] > 1).mean()), t["clipped_fraction"])
        index = 0
        for pt in tr:
            demand(
                pt["ms"] > 0 and pt["wall_ms"] > 0 and pt["updates"] == pt["step"] - max(10, index),
                "timing",
            )
            near(float(history[index : pt["step"], 0].mean(dtype=np.float64)), pt["train"])
            near(float(history[max(10, index) : pt["step"], 1].mean(dtype=np.float64)), pt["norm"])
            demand(
                math.isfinite(pt["val"]) and pt["val"] > 0 and 0 <= pt["acc"] <= 1, "validation curve"
            )
            index = pt["step"]
        if require_sweep:
            demand(set(r["score"]) == {"valid", "test", "dickens"}, "scoring datasets")
        for split, z in r["score"].items():
            loss = v[split + "_nll"]
            hits = v[split + "_hits"]
            demand(z["seq_sha256"] == seq_sha[split], "eval SHA256")
            demand(len(loss) == len(hits) == 1742 and len(loss) * T == z["n"], "scored blocks")
            demand(np.isfinite(loss).all() and loss.min() >= 0 and hits.max() <= T, "eval range")
            nll = float(loss.mean(dtype=np.float64))
            near(nll, z["nll"])
            near(nll / math.log(2), z["bpc"])
            near(math.exp(nll), z["ppl"])
            near(float(hits.sum()) / z["n"], z["acc"])
    timed = (steps - 10) * T * batch
    near(t["steady_ms"], sum(pt["ms"] for pt in tr))
    near(timed * 1000 / t["steady_ms"], t["train_tok_s"])
    near(timed * 1000 / sum(pt["wall_ms"] for pt in tr), t["train_wall_tok_s"])
    inf = r["infer"]
    if require_sweep:
        demand(inf is not None, "missing inference profile")
    if inf:
        demand(
            0 <= inf["kv_check"]["mean_tv"] <= 0.01 and 0 <= inf["kv_check"]["agree"] <= 1,
            "KV consistency",
        )
        for phase in ("prefill", "decode"):
            x = inf[phase]
            demand(x["batch"] == (1 if phase == "decode" else batch), "benchmark batch")
            demand(x["tokens_per_repeat"] % (x["batch"] * T) == 0, "inference count")
            demand(x["workspace"] == (0 if phase == "decode" else WORKSPACE), "workspace")
            demand(x["resident"] == r["bytes"] - 24 + (28 * d if m == "FP16" else 0), "resident model")
            demand(x["arena"] >= x["resident"] + x["workspace"], "inference arena")
            if require_sweep:
                demand(len(x["ms"]) == len(x["wall_ms"]) == 7, "timing repetitions")
            demand(min(x["ms"] + x["wall_ms"]) > 0, "non-positive timing")
            near(1000 * x["tokens_per_repeat"] / median(x["ms"]), x["tok_s"])
            near(1000 * x["tokens_per_repeat"] / median(x["wall_ms"]), x["wall_tok_s"])
            near(1e6 / x["tok_s"], x["us_per_token"])
    weight = folder / "weights" / (rid + ".tdl")
    if d == fit_width(CAPS[-1], m) and s == 101:
        large = folder / "slots" / "32MiB" / (m + ".slot")
        if large.is_file():
            data = large.read_bytes()
            demand(len(data) == CAPS[-1] and sha(data) == r["slots"][str(CAPS[-1])], "32 MiB slot")
            demand(parse(data, slot=True) == (d, m, r["bytes"]), "large slot payload")
            demand(sha(memoryview(data)[: r["bytes"]]) == r["model_sha256"], "large slot SHA256")
            list(fields(data, slot=True))
            return True
    if weight.is_file():
        b = weight.read_bytes()
        demand(sha(b) == r["model_sha256"], "model sha256")
        demand(parse(b) == (d, m, r["bytes"]), "TDL1")
        list(fields(b))
        for cap in expected_slots:
            demand(slot_digest(b, cap) == r["slots"][str(cap)], "fixed slot")
    return weight.is_file()


def records(folder, full_init=False, partial=False, require_sweep=True):
    train, valid, test, letters = corpus()
    seq_sha = {"train": sha(train), "valid": sha(valid), "test": sha(test), "dickens": IDS_SHA}
    rows = {}
    seen = {}
    retained = 0
    for f in sorted(folder.glob("d*-*.json")):
        r = strict_json(f)
        key = (r["d"], r["mode"], r["seed"])
        demand(r["id"] == f.stem and key not in rows, "filename or duplicate")
        try:
            retained += check_record(folder, r, seq_sha, full_init, seen, require_sweep)
        except Exception as e:
            raise ValueError(f"{f.name}: {e}") from e
        rows[key] = r
    if require_sweep and not partial:
        all_keys = {(d, m, s) for d, m in configurations() for s in SEEDS}
        demand(set(rows) == all_keys, f"{len(all_keys - set(rows))} required records missing")
    return rows, retained


def audit(rows, retained):
    rr = list(rows.values())
    return dict(
        verified_runs=len(rr),
        retained_models=retained,
        trained_targets=sum(r["tokens"] for r in rr),
        per_split_predictions=sum(r["score"]["test"]["n"] for r in rr),
        max_reload_gap=max(r["reload_gap"] for r in rr),
        kv_max_tv=max(r["infer"]["kv_check"]["mean_tv"] for r in rr),
        kv_mean_tv=sum(r["infer"]["kv_check"]["mean_tv"] for r in rr) / len(rr),
        kv_top1_agreement=sum(r["infer"]["kv_check"]["agree"] for r in rr) / len(rr),
        kv_tokens=T * len(rr),
        validation_points=sum(len(r["train"]["trace"]) for r in rr),
        training_updates=sum(r["steps"] for r in rr),
        sum_run_hours=sum(r["seconds"] for r in rr) / 3600,
        min_start=min(r["start"] for r in rr),
        max_finish=max(r["finish"] for r in rr),
        data_seeds=sorted(set(r["seed"] for r in rr)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT / "runs")
    p.add_argument("--full-init", action="store_true")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    rr, n = records(a.folder, a.full_init, a.partial, not a.pilot)
    print(json.dumps(audit(rr, n), indent=2))
