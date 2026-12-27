"""Run a finite, resumable sweep in size-aware randomized order. No background service."""

import argparse
import gc
import os
import random
import shutil
import sys
from pathlib import Path

from codec import map_checkpoint
from gpu import GPU, HostPressure, commit_mib
from model import Trainer
from prepare_data import dickens
from spec import (
    BATCH,
    CAPS,
    EXT_CAPS,
    EXT_WIDTHS,
    INTERVAL,
    MODES,
    PRIMARY_CAPS,
    PRIMARY_WIDTHS,
    ROOT,
    SEEDS,
    STEPS,
    WIDTHS,
    corpus,
    disk_bytes,
    fit_width,
)
from train import choose_keep, run, tag


def desired(d, mode, steps, batch, data):
    m = Trainer(None, d, mode, steps=steps, batch=batch, data=data)
    arena = m.arena.size
    # Best checkpoint bytes plus temporary export and initialization, MiB.
    size = disk_bytes(d, mode)
    aux = (0 if map_checkpoint(size) else size) + 32 * d * d
    return (arena + aux + (1 << 20) - 1) // (1 << 20)


def queue(seeds, case_set):
    # Pair all modes within a tier but vary tier and mode order for each seed.
    if case_set == "all":
        yield from queue(seeds, "primary")
        yield from queue(seeds, "extension")
        return
    widths, caps = WIDTHS, CAPS
    if case_set == "primary":
        widths, caps = PRIMARY_WIDTHS, PRIMARY_CAPS
    if case_set == "extension":
        widths, caps = EXT_WIDTHS, EXT_CAPS
    keys = [("width", w) for w in widths] + [("slot", b) for b in caps]
    if case_set == "widths":
        keys = keys[: len(widths)]
    if case_set == "slots":
        keys = keys[len(widths) :]
    seen = set()
    for seed in seeds:
        rng = random.Random(52000 + seed)
        k = keys.copy()
        rng.shuffle(k)
        for key, v in k:
            formats = list(MODES)
            rng.shuffle(formats)
            for f in formats:
                d = v if key == "width" else fit_width(v, f)
                if (d, f, seed) not in seen:
                    seen.add((d, f, seed))
                    yield d, f, seed


def missing(folder, jobs):
    return [(d, f, s) for d, f, s in jobs if not (folder / (tag(d, f, s) + ".json")).is_file()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--interval", type=int, default=INTERVAL)
    parser.add_argument(
        "--case-set", choices=["all", "primary", "extension", "widths", "slots"], default="all"
    )
    parser.add_argument("--lower", type=int, default=0)
    parser.add_argument("--upper", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--reserve", type=int, default=245)
    parser.add_argument("--without-ood", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--descending", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    jobs = [job for job in queue(args.seeds, args.case_set) if args.lower <= job[0] <= args.upper]
    todo = missing(args.folder, jobs)
    if args.descending:
        todo.sort(key=lambda x: -x[0])
    print(f"pending {len(todo)} of {len(jobs)}, commit {commit_mib()} MiB", flush=True)
    if args.list:
        print(*[tag(*job) for job in todo])
        return
    if not todo:
        return
    data = corpus()
    extra = {} if args.without_ood else {"dickens": dickens()}
    need = {(d, m): desired(d, m, args.steps, args.batch, data) for d, m, s in todo}
    if os.name == "nt" and commit_mib() < 330 + args.reserve + min(need.values()):
        print("Not enough host commit to initialize CUDA with the requested reserve.")
        return 10
    g = GPU()
    count = 0
    skipped = []
    try:
        for d, f, s in todo:
            if args.limit and count >= args.limit:
                break
            if os.name == "nt" and commit_mib() < need[d, f] + args.reserve:
                skipped.append((d, f, s))
                continue
            if shutil.disk_usage(args.folder).free < 400 * 1024**2:
                print("Not enough free disk for safe exports.")
                return 12
            print("start", tag(d, f, s), "available", commit_mib(), "estimated", need[d, f], flush=True)
            run(
                g,
                args.folder,
                d,
                f,
                s,
                args.steps,
                args.batch,
                args.interval,
                keep=choose_keep(d, f, s),
                data=data,
                extra=extra,
                verbose=args.verbose,
            )
            count += 1
            gc.collect()
    except HostPressure as exc:
        print("Stopped at a synchronization boundary to release memory.", exc, flush=True)
        return 10
    finally:
        g.close()
    print("completed", count, "resource deferred", len(skipped), flush=True)
    if skipped:
        return 10


if __name__ == "__main__":
    sys.exit(main())
