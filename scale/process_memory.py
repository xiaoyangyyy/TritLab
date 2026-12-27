"""Independent Windows process footprint. Launch a fresh Python + CUDA process per phase.
Unretained weights use an initialized model of the exact same shape and disk format.
This replay measures allocation, not learning or inference quality."""

import argparse
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

from codec import pack, parse
from gpu import GPU, commit_mib
from inference import Inference
from model import Trainer
from spec import (
    BATCH,
    DISK,
    HEADER,
    MODES,
    QUANT,
    ROOT,
    STEPS,
    configurations,
    corpus,
    disk_bytes,
    fit_width,
    initial,
    matrix,
)
from train import dump, tag
from wddm import ProcessVRAM

PHASES = ("train", "prefill", "decode")


def untrained(d, mode, seed=101):
    dest = bytearray(HEADER.size)
    for key, v, _off in initial(d, seed):
        if mode not in QUANT or not matrix(key):
            dest.extend(v.astype("<f2" if mode == "FP16" else "<f4", copy=False).tobytes())
        else:
            u = np.abs(v)
            if mode == "T3":
                mask = u > 0.7 * u.mean(-1, keepdims=True)
                q = (np.sign(v) * mask).astype(np.int8)
                sc = (u * mask).sum(-1) / np.maximum(1, mask.sum(-1))
            else:
                r = 7 if mode == "INT4" else 127
                sc = np.maximum(1e-12, u.max(-1) / r)
                q = np.rint(v / sc[:, None]).clip(-r, r).astype(np.int8)
            dest.extend(sc.astype("<f4").tobytes())
            dest.extend(pack(q.reshape(-1), mode))
    HEADER.pack_into(dest, 0, b"TDL1", b"gpt", DISK[mode].encode(), d, len(dest) - 24, 0)
    crc = zlib.crc32(memoryview(dest)[24:], zlib.crc32(dest[:20]))
    struct.pack_into("<I", dest, 20, crc)
    if parse(dest) != (d, mode, disk_bytes(d, mode)):
        raise AssertionError("stream")
    return dest


def child(d, mode, phase, folder):
    weight = folder / "weights" / (tag(d, mode, 101) + ".tdl")
    if d == fit_width(32 << 20, mode):
        weight = folder / "slots" / "32MiB" / (mode + ".slot")
    if phase != "train":
        blob = weight.read_bytes() if weight.is_file() else untrained(d, mode)
    g = GPU()
    ctr = ProcessVRAM()
    points = []

    def record(name):
        g.call("syncgpu")
        points.append(dict(stage=name, **ctr.read(), cuda_free=g.free()))

    try:
        record("context")
        if phase == "train":
            m = Trainer(g, d, mode, seed=101, steps=STEPS, batch=BATCH).start()
        else:
            m = Inference(g, blob, phase, BATCH)
        try:
            record("allocated")
            if phase == "train":
                for _ in range(5):
                    m.training_op()
                record("eager")
                g.capture(m.training_op)
                record("graph")
                for i in range(3):
                    g.call("repeat", 5)
                    record(f"train_{i}")
                m.evaluate(m.valid[:TINY_EVAL])
                record("training_validation")
                g.call("repeat", 3)
                record("replay")
            else:
                seq = corpus()[2]
                m.setup(seq)
                record("graph")
                for i in range(4):
                    g.call("repeat", 128 if phase == "decode" else 6)
                    record(f"replay_{i}")
            footprint = m.arena.stats()
            record("end")
        finally:
            m.close()
        observed = max(p["dedicated"] for p in points)
        if observed < footprint["arena"] * 0.9:
            raise ValueError(f"counter inconsistent {observed}, {footprint['arena']}")
        record("released")
        out = dict(
            d=d,
            mode=mode,
            phase=phase,
            arena=footprint["arena"],
            context=points[0]["dedicated"],
            source="train" if phase == "train" else "selected" if weight.is_file() else "initializer",
            dedicated_peak=observed,
            shared_peak=max(p["shared"] for p in points[:-1]),
            total_peak=max(p["total"] for p in points[:-1]),
            samples=points,
            gpu=g.version,
        )
        return out
    finally:
        ctr.close()
        g.close()


TINY_EVAL = 2049


def replay_reserve(d, mode, phase):
    """Approximate concurrent system commit for a fresh child on WDDM.

    The child also checks the live CUDA and system counters before cudaMalloc.
    No optimizer or training gradients need to be allocated for decode.
    """
    if phase == "train":
        arena = Trainer(None, d, mode).arena.size
        buffers = arena + 32 * d * d
    else:
        file_size = disk_bytes(d, mode)
        # Model on the host and device plus activation, row expansion and packing scratch.
        buffers = max(2 * file_size + 72 * 1024 * d + 8 * d * d + (16 << 20), file_size + 96 * d * d)
    return 800 + (buffers + (1 << 20) - 1) // (1 << 20)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--child", nargs=3, metavar=("WIDTH", "FORMAT", "PHASE"))
    p.add_argument("--folder", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "memory")
    p.add_argument("--widths", nargs="+", type=int)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--phases", nargs="+", choices=PHASES, default=PHASES)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)

    def path(d, m, phase):
        return a.out / f"d{d:04d}-{m}-{phase}.json"

    if a.child:
        x, m, phase = a.child
        d = int(x)
        obs = child(d, m, phase, a.folder)
        dump(path(d, m, phase), obs)
        print(
            d,
            m,
            phase,
            round(obs["arena"] / 2**20, 3),
            round(obs["dedicated_peak"] / 2**20, 3),
            flush=True,
        )
        return
    if os.name != "nt":
        raise SystemExit(
            "Process-level counters require Windows. The allocation logs are platform independent."
        )
    cases = configurations() if not a.widths else [(d, m) for d in a.widths for m in a.modes]
    skipped = []
    for d, m in cases:
        if m not in a.modes:
            continue
        for phase in a.phases:
            if path(d, m, phase).is_file():
                continue
            required = replay_reserve(d, m, phase)
            if commit_mib() < required:
                skipped.append((d, m, phase, required))
                continue
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--child",
                str(d),
                m,
                phase,
                "--folder",
                str(a.folder),
                "--out",
                str(a.out),
            ]
            subprocess.run(cmd, check=True)
    if skipped:
        print("Deferred until host commit is available (MiB)", skipped, flush=True)
        raise SystemExit(10)


if __name__ == "__main__":
    main()
