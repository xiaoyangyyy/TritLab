"""Run one or more matched character-prediction experiments. Saves atomic JSON checkpoints."""

import argparse
import datetime as dt
import gc
import json
import math
import mmap
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from codec import blob_from_training, parse, slot_bytes, slot_digest
from gpu import GPU, check_commit, commit_mib
from inference import benchmark, score
from model import Trainer
from spec import (
    BATCH,
    CAPS,
    GRADSCALE,
    INTERVAL,
    MODES,
    ROOT,
    SEEDS,
    STEPS,
    T,
    configurations,
    corpus,
    disk_bytes,
    fit_width,
    params,
    peak_lr,
    sha,
)
from temperature import sensor, temperature


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def tag(d, mode, seed):
    return f"d{d:04d}-{mode}-{seed}"


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def dump(path, x):
    atomic(
        path, (json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
    )


def telemetry():
    try:
        q = "name,driver_version,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.free,utilization.gpu"
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader,nounits"],
            text=True,
            timeout=12,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).splitlines()[0]
        return dict(zip(q.split(","), [v.strip() for v in line.split(",")]))
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired, IndexError):
        return {}


def thermal_guard():
    """Check between timed blocks. Do not modify device or OS settings."""

    def temp():
        value = temperature()
        if value is not None:
            return value
        try:
            return int(telemetry().get("temperature.gpu", -1))
        except ValueError:
            return -1

    t = temp()
    start = time.perf_counter()
    if t >= 85:
        while temp() > 80:
            if time.perf_counter() - start > 120:
                raise RuntimeError("Temperature stayed high while idle")
            time.sleep(1.5)
    return t, round(time.perf_counter() - start, 3)


def learn(gpu, d, mode, seed, steps, batch, interval, lr_mul, data, verbose=False):
    t0 = time.perf_counter()
    m = Trainer(gpu, d, mode, seed, steps, batch, lr_mul, data)
    m.start()
    try:
        meta = dict(ids=m.ids, peak_lr=peak_lr(d) * lr_mul, memory=m.arena.stats(), grad_scale=GRADSCALE)
        meta["temperature_probe"] = "NVML" if sensor() is not None else "nvidia-smi"
        start = time.perf_counter()
        for _ in range(5):
            m.training_op()
        gpu.call("syncgpu")
        check_commit()
        gpu.capture(m.training_op)
        gpu.call("repeat", 5)
        gpu.call("syncgpu")
        overhead = time.perf_counter() - start
        # No untimed extra optimization. First ten updates count toward learning, not throughput.
        trace = []
        best = math.inf
        winner = None
        last = 10
        elapsed = 0.0
        last_check = time.perf_counter()
        cooling = []
        checkpoints = sorted(set(range(interval, steps + 1, interval)) | {steps})
        for step in checkpoints:
            if step <= last:
                raise ValueError("checkpoints must be >10 and increasing")
            remaining = step - last
            ms = wall = 0.0
            # Bound uninterrupted compute before a temperature check on the extra-large models.
            chunk = remaining if d <= 1024 else max(20, int(200 * (1024 / d) ** 2))
            while remaining:
                check_commit()
                count = min(remaining, chunk)
                ms_part, wall_part = gpu.timed(count)
                ms += ms_part
                wall += wall_part
                remaining -= count
                if remaining and time.perf_counter() - last_check >= 5.0:
                    temp, stopped = thermal_guard()
                    cooling.append(dict(step=step - remaining, temperature=temp, pause=stopped))
                    last_check = time.perf_counter()
            elapsed += ms
            log = m.log.get((step, 2))
            if not np.isfinite(log).all():
                raise FloatingPointError("nonfinite train loss or gradient")
            if int(m.step.get(1, np.int32)[0]) != step:
                raise RuntimeError("step counter")
            val = m.evaluate(m.valid)
            rec = dict(
                step=step,
                updates=step - last,
                ms=ms,
                wall_ms=wall,
                train=float(log[trace[-1]["step"] if trace else 0 :, 0].mean(dtype=np.float64)),
                norm=float(log[last:, 1].mean(dtype=np.float64)),
                val=val["nll"],
                acc=val["acc"],
            )
            trace.append(rec)
            if time.perf_counter() - last_check >= 5.0:
                temp, stopped = thermal_guard()
                cooling.append(dict(step=step, temperature=temp, pause=stopped))
                last_check = time.perf_counter()
            if val["nll"] < best:
                check_commit()
                best = val["nll"]
                beststep = step
                winner, zeros = blob_from_training(m, winner)
            if verbose:
                print(
                    "   ",
                    step,
                    "val",
                    round(val["ppl"], 4),
                    "training tok/s",
                    round((step - last) * m.n * 1e3 / ms),
                    "commit",
                    commit_mib(),
                    flush=True,
                )
            last = step
        if parse(winner) != (d, mode, disk_bytes(d, mode)):
            raise AssertionError("size/header")
        meta.update(
            trace=trace,
            best_step=beststep,
            best_val=best,
            zero_weights=zeros,
            export_storage="mapped" if isinstance(winner, mmap.mmap) else "RAM",
            train_tok_s=(steps - 10) * m.n * 1000 / elapsed,
            steady_ms=elapsed,
            train_wall_tok_s=(steps - 10) * m.n * 1000 / sum(x["wall_ms"] for x in trace),
            setup_10_s=overhead,
            train_full_s=time.perf_counter() - t0,
            final_train=trace[-1]["train"],
            last_val=trace[-1]["val"],
            gradnorm_max=float(log[:, 1].max()),
            clipped_fraction=float((log[:, 1] > 1).mean()),
            history_sha256=sha(log),
            thermal=cooling,
        )
        return winner, meta, log
    finally:
        m.close()


def run(
    gpu,
    folder,
    d,
    mode,
    seed,
    steps=STEPS,
    batch=BATCH,
    interval=INTERVAL,
    lr_mul=1.0,
    keep=False,
    groups=7,
    target_ms=35,
    data=None,
    verbose=False,
    extra=None,
    profile=True,
):
    run_id = tag(d, mode, seed)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (run_id + ".json")
    if path.is_file():
        prev = json.loads(path.read_text(encoding="utf8"))
        if (steps, batch, interval, lr_mul) != (
            prev["steps"],
            prev["batch"],
            prev["interval"],
            prev["lr_mul"],
        ):
            raise ValueError(f"config collision in {path}")
        return prev
    if steps <= 10 or interval <= 10 or batch <= 0:
        raise ValueError("check steps, interval and batch")
    data = data or corpus()
    start = stamp()
    info = telemetry()
    if info.get("temperature.gpu", "").isdigit() and int(info["temperature.gpu"]) >= 85:
        thermal_guard()
    t0 = time.perf_counter()
    winner, meta, history = learn(gpu, d, mode, seed, steps, batch, interval, lr_mul, data, verbose)
    after = telemetry()
    valid, test = data[1:3]
    seqs = {"valid": valid, "test": test}
    if extra:
        seqs.update(extra)
    scores = score(gpu, winner, seqs, batch)
    valid_gap = abs(meta["best_val"] - scores["valid"][0]["nll"])
    if valid_gap > 1e-5:
        raise AssertionError(f"reload val gap {valid_gap}")
    bench = benchmark(gpu, winner, test, batch, groups, target_ms, seed % 2 == 0) if profile else None
    # Per-block sufficient statistics for independently recomputing every held-out mean.
    results = {}
    archive = {"train": history}
    for key, (metric, loss, pred) in scores.items():
        truth = seqs[key][1 : len(loss) + 1]
        archive[key + "_nll"] = loss.reshape(-1, T).mean(1, dtype=np.float64)
        archive[key + "_hits"] = (pred == truth).reshape(-1, T).sum(1, dtype=np.uint8)
        results[key] = {
            **metric,
            "seq_sha256": sha(seqs[key]),
            "loss_sha256": sha(loss),
            "pred_sha256": sha(pred.astype(np.uint8)),
        }
    packet = dict(
        id=run_id,
        mode=mode,
        d=d,
        params=params(d),
        seed=seed,
        steps=steps,
        batch=batch,
        tokens=steps * batch * T,
        interval=interval,
        lr_mul=lr_mul,
        start=start,
        finish=stamp(),
        train=meta,
        infer=bench,
        score=results,
        reload_gap=valid_gap,
        bytes=len(winner),
        model_sha256=sha(winner),
        slots={str(cap): slot_digest(winner, cap) for cap in CAPS if fit_width(cap, mode) == d},
        gpu=gpu.version,
        before=info,
        after=after,
        seconds=time.perf_counter() - t0,
    )
    if keep:
        if d == fit_width(CAPS[-1], mode) and seed == 101 and lr_mul == 1:
            dest = folder / "slots" / "32MiB"
            dest.mkdir(exist_ok=True, parents=True)
            atomic(dest / (mode + ".slot"), slot_bytes(winner, CAPS[-1]))
        else:
            dest = folder / "weights"
            dest.mkdir(exist_ok=True)
            atomic(dest / (run_id + ".tdl"), winner)
    if (
        os.environ.get("TRITLAB_CACHE_PROBES") == "1"
        and seed == 101
        and d in (1024, 2048)
        and mode != "T3"
        and lr_mul == 1
        and shutil.disk_usage(folder).free > len(winner) + (1250 << 20)
    ):
        dest = folder / "auxiliary"
        dest.mkdir(exist_ok=True)
        atomic(dest / (run_id + ".tdl"), winner)
    arr = folder / (run_id + ".npz")
    with arr.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **archive)
    arr.with_suffix(".part").replace(arr)
    packet["archive_sha256"] = sha(arr.read_bytes())
    dump(path, packet)
    print(
        stamp(),
        run_id,
        round(packet["seconds"], 1),
        "s",
        "test",
        round(results["test"]["ppl"], 4),
        "best",
        meta["best_step"],
        "tok/s",
        round(meta["train_tok_s"]),
        "commit",
        commit_mib(),
        flush=True,
    )
    return packet


def choose_keep(d, mode, seed):
    return seed == SEEDS[0] and (
        d == 96
        or (mode == "T3" and d in (64, 192, 384, 768, 1024, 2048))
        or d == fit_width(CAPS[2], mode)
        or d == fit_width(CAPS[-1], mode)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    p.add_argument("--widths", type=int, nargs="+", default=[96])
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--seeds", type=int, nargs="+", default=[101])
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--interval", type=int, default=INTERVAL)
    p.add_argument("--lr-mul", type=float, default=1.0)
    p.add_argument("--groups", type=int, default=7)
    p.add_argument("--target-ms", type=int, default=35)
    p.add_argument("--keep", choices=["all", "none", "selected"], default="selected")
    p.add_argument("--all", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--no-speed", action="store_true")
    a = p.parse_args()
    cases = configurations() if a.all else [(d, mode) for d in a.widths for mode in a.modes]
    seeds = SEEDS if a.all else a.seeds
    gpu = GPU()
    try:
        for seed in seeds:
            if a.all:
                random.Random(seed + 917).shuffle(cases)
            for d, mode in cases:
                keep = a.keep == "all" or a.keep == "selected" and choose_keep(d, mode, seed)
                run(
                    gpu,
                    a.out,
                    d,
                    mode,
                    seed,
                    a.steps,
                    a.batch,
                    a.interval,
                    a.lr_mul,
                    keep,
                    a.groups,
                    a.target_ms,
                    verbose=a.verbose,
                    profile=not a.no_speed,
                )
                gc.collect()
    finally:
        gpu.close()


if __name__ == "__main__":
    main()
