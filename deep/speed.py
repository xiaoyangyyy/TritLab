"""Measure two distinct deployment paths. All times are warm timings, CPU only."""

import argparse
import gc
import json
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np

from datasets import lm_windows, text_data


def write(path, metrics):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(metrics, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
    )


def benchmark(callbacks, unit_count, rounds=31):
    for cb in callbacks.values():
        for _ in range(4):
            cb()
    samples = {k: [] for k in callbacks}
    g = random.Random(9814)
    keys = list(callbacks)
    gc.collect()
    gc.disable()
    try:
        for _ in range(rounds):
            g.shuffle(keys)
            for k in keys:
                cb = callbacks[k]
                t = time.perf_counter_ns()
                cb()
                elapsed = time.perf_counter_ns() - t
                samples[k].append(elapsed / (unit_count * 1000))
    finally:
        gc.enable()
    ref = samples["FP32"]
    return {
        key: dict(
            median_us=statistics.median(row),
            p10_us=float(np.quantile(row, 0.1)),
            p90_us=float(np.quantile(row, 0.9)),
            median_ratio=float(np.median(np.array(ref) / row)),
            raw_us=row,
        )
        for key, row in samples.items()
    }


def fpath(path, seed, label):
    sub = "FP32" if label in ("FP16", "PTQ") else label
    return path / f"{seed}-{sub}" / (label + ".tdl")


def native_speed(root):
    from native import Decoder, library

    lib = library()
    x, _ = lm_windows(text_data()[2], 64)
    inputs = x[:8].flatten().astype(np.uint8)
    path = root / "gpt-96-2400"
    models = {k: Decoder(lib, fpath(path, 101, k)) for k in ("FP32", "FP16", "W8", "W4", "B1", "T3")}
    models["T3A8"] = Decoder(lib, fpath(path, 101, "T3"), "T3A8")
    models["T3-expanded"] = Decoder(lib, fpath(path, 101, "T3"), "FP32")
    out = np.empty((len(inputs), 65), "f4")
    functions = {k: (lambda m=net: m(inputs, out)) for k, net in models.items()}
    result = benchmark(functions, len(inputs))
    for k, m in models.items():
        result[k]["resident_weights"] = m.resident
    print("AVX2 decoder", [(k, round(v["median_us"], 3)) for k, v in result.items()], flush=True)
    return dict(
        arch="gpt",
        seed=101,
        batch=1,
        context=64,
        targets_per_round=len(inputs),
        unit="character",
        cpu=platform.processor(),
        threads=1,
        kv_cache_bytes=3 * 2 * 64 * 96 * 4,
        results=result,
    )


def audit_native(root, all_seeds=False, only_a8=False):
    from native import Decoder, library

    lib = library()
    x, y = lm_windows(text_data()[2], 64)
    ix = x.ravel().astype("u1")
    truth = y.ravel()
    path = root / "gpt-96-2400"
    result = {}
    if only_a8:
        result = json.loads((root / "checks" / "native.json").read_text(encoding="utf8"))
    for seed in range(101, 107) if all_seeds else [101]:
        for label in ["T3", "T3A8", "FP32", "W8", "B1", "FP16", "PTQ", "W4"]:
            if only_a8 and label != "T3A8":
                continue
            if seed != 101 and label not in ["T3", "T3A8"]:
                continue
            path0 = fpath(path, seed, "T3" if label == "T3A8" else label)
            test = Decoder(lib, path0, "T3A8" if label == "T3A8" else None)
            control = Decoder(lib, path0, "REF8" if label == "T3A8" else "FP32")
            ref = np.load(path0.with_suffix(".npz"), allow_pickle=False)
            guess = ref["pred"]
            loss = ref["loss"]
            ref.close()
            diffs = swaps = 0
            near = []
            worst = err_sum = total = hit = 0
            for j in range(0, len(ix), 4096):
                part = ix[j : j + 4096]
                sl = slice(j, j + len(part))
                new = test(part)
                baseline = control(part)
                worst = max(worst, float(np.max(np.abs(new - baseline))))
                pred = new.argmax(1)
                swaps += int((pred != baseline.argmax(1)).sum())
                diffs += int((pred != guess[sl]).sum())
                if label != "T3A8":
                    for u in np.flatnonzero(pred != guess[sl])[:5]:
                        best = int(pred[u])
                        alt = int(guess[j + u])
                        near.append(
                            dict(
                                index=int(j + u),
                                cpu=best,
                                torch=alt,
                                cpu_gap=float(new[u, best] - new[u, alt]),
                                expanded_gap=float(baseline[u, best] - baseline[u, alt]),
                            )
                        )
                hit += int((pred == truth[sl]).sum())
                logits = new.astype(np.float64)
                logits -= logits.max(1, keepdims=True)
                nll = np.log(np.exp(logits).sum(1)) - logits[np.arange(len(part)), truth[sl]]
                err_sum += float(np.abs(nll - loss[sl]).sum())
                total += float(nll.sum())
            if worst > (0 if label == "T3A8" else 5e-4):
                raise AssertionError((label, worst))
            if label != "T3A8" and err_sum / len(ix) > 5e-5:
                raise AssertionError((label, err_sum))
            row = dict(
                count=len(ix),
                accuracy=hit / len(ix),
                nll=total / len(ix),
                ppl=float(np.exp(total / len(ix))),
                cpu_reference="unpacked-int8" if label == "T3A8" else "expanded-fp32",
                max_abs_logit_error=worst,
                disagree_cpu=swaps,
                disagree_with_torch=diffs,
                mae_nll_vs_torch=err_sum / len(ix),
                differences=near[:10],
            )
            result[f"{seed}-{label}"] = row
            print(seed, label, round(row["ppl"], 4), worst, diffs, flush=True)
            write(root / "checks" / "native.json", result)
    return result


def torch_speed(root):
    import torch

    from datasets import fashion
    from graph import graph_data
    from packed import load
    from vision_text import normalized

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = dict(cpu=platform.processor(), torch=torch.__version__, threads=1, seed=101, tasks={})
    x, _ = lm_windows(text_data()[2], 64)
    img = normalized(torch.from_numpy(fashion()[2][0][:32])).contiguous(
        memory_format=torch.channels_last
    )
    features, adj, _ = graph_data()
    tasks = [
        ("gcn", "gcn-32-20", (features, adj), 2, "graph"),
        ("cnn-1", "cnn-16-2200", (img[:1],), 48, "image"),
        ("cnn-32", "cnn-16-2200", (img,), 6, "batch32"),
        ("gpt", "gpt-96-2400", (torch.from_numpy(x[:1]),), 16, "block64"),
    ]
    with torch.inference_mode():
        for tag, folder, arg, n, unit in tasks:
            models = {k: load(fpath(root / folder, 101, k)) for k in ("FP32", "FP16", "W8", "B1", "T3")}
            if tag.startswith("cnn"):
                for m in models.values():
                    m.to(memory_format=torch.channels_last)

            def timed(net, n=n, arg=arg):
                for _ in range(n):
                    net(*arg)

            r = benchmark({k: (lambda m=net: timed(m)) for k, net in models.items()}, n)
            print(tag, [(k, round(v["median_us"], 2)) for k, v in r.items()], flush=True)
            result["tasks"][tag] = dict(unit=unit, loops=n, results=r)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["native", "torch", "audit"])
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--all-seeds", action="store_true")
    p.add_argument("--only-a8", action="store_true", help="recheck the A8 path in an existing audit")
    args = p.parse_args()
    if args.task == "audit":
        audit_native(args.root, args.all_seeds, args.only_a8)
    else:
        output = native_speed(args.root) if args.task == "native" else torch_speed(args.root)
        write(args.root / "checks" / ("speed-" + args.task + ".json"), output)
