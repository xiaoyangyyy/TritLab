"""Paired circular moving-block and seed bootstrap, conditional on these two texts.
Every model sees identical resampled positions and matched training seeds.
This sensitivity analysis complements the preset t intervals over training seeds."""

import argparse
import math
from pathlib import Path

import numpy as np

from analyze import save_csv
from audit import run_id
from spec import CAPS, MODES, ROOT, SEEDS, WIDTHS, T, fit_width


def weights(nblocks, k, nseeds, R, seed=67103):
    """Resample consecutive windows, retaining exactly nblocks per repetition."""
    rng = np.random.default_rng(seed)
    reps = rng.multinomial(nseeds, [1 / nseeds] * nseeds, size=R).astype(np.float32)
    full, tail = divmod(nblocks, k)
    draws = rng.integers(0, nblocks, (R, full + (tail > 0)), dtype=np.int32)
    idx = np.arange(R)[:, None]
    # Difference array gives circular interval multiplicities.
    weights = np.zeros((R, nblocks + 1), np.int32)
    ends = draws + k
    if tail:
        ends[:, -1] = draws[:, -1] + tail
    np.add.at(weights, (idx, draws), 1)
    np.add.at(weights, (idx, ends % nblocks), -1)
    weights[:, 0] += (ends >= nblocks).sum(axis=1, dtype=np.int32)
    weights = np.cumsum(weights[:, :-1], axis=1, dtype=np.int32)
    if not (np.all(weights >= 0) and np.all(weights.sum(1) == nblocks)):
        raise AssertionError("resampled length")
    return weights.astype(np.float32) / np.float32(nblocks), reps / np.float32(nseeds)


def summaries(root=ROOT / "runs", widths=WIDTHS, caps=CAPS, reps=4096, blocks=16, seeds=SEEDS):
    table = []
    endpoint = []
    n = 1742
    wc, ws = weights(n, blocks, len(seeds), reps)

    def read(d, m):
        keys = {}
        for name in ("test", "dickens"):
            keys[name] = []
        for s in seeds:
            with np.load(root / (run_id(d, m, s) + ".npz"), allow_pickle=False) as f:
                for name in keys:
                    keys[name].append(f[name + "_nll"] / math.log(2))
        return {k: np.array(v) for k, v in keys.items()}

    for kind, levels in (("width", widths), ("slot", caps)):
        for m in MODES[:-1]:
            bounds = {}
            for level in levels:
                d0, d1 = (
                    (level, level) if kind == "width" else (fit_width(level, m), fit_width(level, "T3"))
                )
                baseline, trial = read(d0, m), read(d1, "T3")
                for split in trial:
                    diff = trial[split] - baseline[split]
                    if diff.shape != (len(seeds), n):
                        raise ValueError("blocks")
                    varied = wc @ diff.astype(np.float32).T
                    boot = (varied * ws).sum(axis=1)
                    low, high = np.quantile(boot, [0.025, 0.975])
                    row = dict(
                        kind=kind,
                        level=level,
                        baseline=m,
                        split=split,
                        blocks=blocks,
                        target_span=blocks * T,
                        reps=reps,
                        seeds=len(seeds),
                        mean=diff.mean().item(),
                        low=float(low),
                        high=float(high),
                        fraction_below_zero=float(np.mean(boot < 0)),
                    )
                    table.append(row)
                    if level == levels[0]:
                        bounds[split] = (diff.mean().item(), boot)
                    if level == levels[-1]:
                        first, starts = bounds[split]
                        lo, hi = np.quantile(boot - starts, [0.025, 0.975])
                        endpoint.append(
                            dict(
                                kind=kind,
                                baseline=m,
                                split=split,
                                start=levels[0],
                                end=level,
                                target_span=blocks * T,
                                reps=reps,
                                change=row["mean"] - first,
                                low=float(lo),
                                high=float(hi),
                            )
                        )
    return table, endpoint


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "tables")
    p.add_argument("--reps", type=int, default=4096)
    p.add_argument("--blocks", type=int, default=16)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    scores, changes = summaries(a.root, reps=a.reps, blocks=a.blocks)
    save_csv(a.out / f"resample_{a.blocks * T}.csv", scores)
    save_csv(a.out / f"resample_change_{a.blocks * T}.csv", changes)
    print(len(scores), "estimates", len(changes), "endpoint changes")
