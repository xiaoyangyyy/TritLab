"""Check the consequences of changing arithmetic, with the same trained TDL1 payload.
The main sweep compares weight precision. These additional A8/A4 trials also quantize activations."""

import argparse
import gc
from pathlib import Path
from statistics import median

from analyze import save_csv
from audit import run_id, strict_json
from codec import parse
from gpu import GPU
from inference import benchmark, score
from prepare_data import dickens
from spec import BATCH, INTERVAL, MODES, ROOT, STEPS, corpus, fit_width, sha
from train import dump, learn, thermal_guard

VARIANTS = {
    "T3": ("main", "A8"),
    "INT4": ("main", "A8", "A4"),
    "INT8": ("main", "A8"),
    "FP32": ("main", "BLAS"),
    "FP16": ("main", "BLAS"),
}


def tasks():
    for model in MODES:
        yield "p345k", 96, model
        yield "oneMiB", fit_width(1 << 20, model), model
        yield "largeSlot", fit_width(32 << 20, model), model
    for d in (1024, 2048):
        for model in MODES:
            yield f"d{d}", d, model
    for d in (64, 192, 384, 768):
        yield f"d{d}", d, "T3"


def weights(g, folder, d, mode, dataset):
    name = run_id(d, mode, 101)
    ref = strict_json(folder / (name + ".json"))
    if d == fit_width(32 << 20, mode):
        slot = folder / "slots" / "32MiB" / (mode + ".slot")
        if slot.is_file():
            raw = slot.read_bytes()
            if len(raw) != 32 << 20 or sha(raw) != ref["slots"][str(32 << 20)]:
                raise ValueError("invalid fixed capacity model")
            k, m, n = parse(raw, slot=True)
            if (k, m) != (d, mode):
                raise ValueError("slot metadata")
            return raw[:n], sha(raw[:n]) == ref["model_sha256"], "fixed slot"
    for sub in ("weights", "auxiliary"):
        file = folder / sub / (name + ".tdl")
        if file.is_file():
            buf = file.read_bytes()
            return buf, ref["model_sha256"] == sha(buf), "retained" if sub == "weights" else "cache"
    # Regenerate any unretained payload with the same seed, schedule and graph. Do not
    # compare scores across different payloads. Record bitwise determinism explicitly.
    print("Regenerating", name, flush=True)
    buf, training, trace = learn(g, d, mode, 101, STEPS, BATCH, INTERVAL, 1.0, dataset)
    if training["ids"] != ref["train"]["ids"]:
        raise ValueError("changed pairing")
    return buf, ref["model_sha256"] == sha(buf), "regenerated"


def exercise(gpu, blob, data, tag, groups=7, timing_ms=60):
    d, m, _ = parse(blob)
    variants = VARIANTS[m]
    splits = {"test": data[2], "dickens": dickens()}
    result = dict(tier=tag, d=d, mode=m, sha=sha(blob), file_bytes=len(blob), paths={})
    # BLAS changes only decode, so its batched score equals the base path.
    for variant in variants:
        if variant == "BLAS":
            result["paths"][variant] = {"scores": result["paths"]["main"]["scores"], "times": []}
            continue
        z = score(gpu, blob, splits, variant=variant)
        metrics = {k: v[0] for k, v in z.items()}
        result["paths"][variant] = dict(scores=metrics, times=[])
        thermal_guard()
    for i in range(4):
        for variant in variants if i % 2 == 0 else reversed(variants):
            profile = benchmark(
                gpu,
                blob,
                data[2],
                groups=groups,
                target_ms=timing_ms,
                decode_first=i % 2 == 1,
                variant=variant,
            )
            result["paths"][variant]["times"].append(profile)
            thermal_guard()
    return result


def summarize(folder, output, partial=False):
    rows = []
    for level, d, m in tasks():
        path = folder / (run_id(d, m, 101) + ".json")
        if not path.exists() and partial:
            continue
        r = strict_json(path)
        if (r["tier"], r["d"], r["mode"]) != (level, d, m):
            raise ValueError("arithmetic test entry")
        base = r["paths"]["main"]
        for v, obj in r["paths"].items():
            times = obj["times"]
            if len(times) != 4:
                raise ValueError("missing time")

            def speed(seq, phase):
                return median(p[phase]["tok_s"] for p in seq)

            z = obj["scores"]["test"]
            rec = dict(
                tier=level,
                d=d,
                mode=m,
                variant=v,
                seed=101,
                matched_hash=int(r["identical"]),
                file_bytes=r["file_bytes"],
                ppl=z["ppl"],
                ppl_change=z["ppl"] / base["scores"]["test"]["ppl"] - 1,
                acc=z["acc"],
                ood_ppl=obj["scores"]["dickens"]["ppl"],
                kv_tv_max=max(p["kv_check"]["mean_tv"] for p in times),
            )
            for ph in ["prefill", "decode"]:
                rec[ph + "_tps"] = speed(times, ph)
                rec[ph + "_ratio"] = speed(times, ph) / speed(base["times"], ph)
                rec[ph + "_memory"] = times[0][ph]["arena"]
            rows.append(rec)
    output.mkdir(exist_ok=True)
    save_csv(output / "integer_paths.csv", rows)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "arithmetic")
    p.add_argument("--tier", nargs="+")
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    if a.summarize:
        print(len(summarize(a.out, ROOT / "tables")), "arithmetic measurements")
        return
    a.out.mkdir(exist_ok=True)
    gpu = GPU("integer")
    data = corpus()
    try:
        for tag, d, mode in tasks():
            if a.tier and tag not in a.tier:
                continue
            rid = run_id(d, mode, 101)
            path = a.out / (rid + ".json")
            if path.is_file():
                continue
            print("Arithmetic", tag, rid, flush=True)
            raw, same, origin = weights(gpu, a.folder, d, mode, data)
            r = exercise(gpu, raw, data, tag)
            r.update(identical=same, source=origin)
            dump(path, r)
            print(
                "success",
                same,
                [(k, round(v["scores"]["test"]["ppl"], 3)) for k, v in r["paths"].items()],
                flush=True,
            )
            del r, raw
            gc.collect()
    finally:
        gpu.close()
    summarize(a.out, ROOT / "tables", True)


if __name__ == "__main__":
    main()
