"""Check the real saved models, including largest tiers, through independent NumPy matmuls.
Take the same prespecified 16 complete blocks from each held-out split, including both ends."""

import argparse
from pathlib import Path

import numpy as np

from audit import demand, run_id, strict_json
from codec import parse
from cpu import Decoder, softmax
from spec import MODES, ROOT, T, V, corpus, fit_width, sha, targets
from train import dump

INDICES = np.linspace(0, 1741, 16, dtype=int)


def sources(folder):
    for p in sorted((folder / "weights").glob("*.tdl")):
        yield p
    for m in MODES:
        slot = folder / "slots" / "32MiB" / (m + ".slot")
        if slot.exists():
            yield slot


def compare(model, folder):
    data = np.memmap(model, mode="r", dtype=np.uint8)
    d, m, n = parse(data, slot=True)
    rid = run_id(d, m, 101)
    ref = strict_json(folder / (rid + ".json"))
    demand(sha(memoryview(data)[:n]) == ref["model_sha256"], "different model")
    if len(data) > n:
        demand(
            len(data) == 32 << 20
            and fit_width(len(data), m) == d
            and sha(data) == ref["slots"][str(len(data))],
            "fixed slot",
        )
    net = Decoder(data, stream=True)
    _, val, test, _ = corpus()
    out = []
    with np.load(folder / (rid + ".npz"), allow_pickle=False) as f:
        for split, seq in (("valid", val), ("test", test)):
            N = targets(seq)
            x = seq[:N].reshape(-1, T)[INDICES]
            y = seq[1 : N + 1].reshape(-1, T)[INDICES]
            z = net.forward(x).astype(np.float64)
            a = softmax(z.reshape(-1, V))
            losses = -np.log(a[np.arange(y.size), y.ravel()]).reshape(y.shape).mean(1)
            hits = (z.argmax(-1) == y).sum(1)
            stored = f[split + "_nll"][INDICES]
            saved_hits = f[split + "_hits"][INDICES]
            err = np.abs(losses - stored)
            hit_gap = np.abs(hits - saved_hits)
            if not np.isfinite(err).all() or err.max() > 0.002 or hit_gap.max() > 2:
                raise ValueError(f"{rid} {split} {err} {hit_gap}")
            out.append(
                dict(
                    id=rid,
                    split=split,
                    sha256=ref["model_sha256"],
                    count=int(y.size),
                    indices=INDICES.tolist(),
                    cpu_nll=losses.tolist(),
                    cpu_hits=hits.tolist(),
                    max_nll_gap=float(err.max()),
                    max_block_hit_gap=int(hit_gap.max()),
                    mean_nll_gap=float(abs(losses.mean() - stored.mean())),
                )
            )
    return out


def check_results(rows, folder, strict=True):
    expected = {(x["id"], x["split"]) for x in rows}
    demand(len(expected) == len(rows), "duplicate CPU score")
    if strict:
        demand(len(rows) == 42, "expected validation and test scores for all 21 models")
        identifiers = set()
        for f in sources(folder):
            d, m, _ = parse(np.memmap(f, dtype=np.uint8, mode="r"), slot=True)
            identifiers.add(run_id(d, m, 101))
        demand(expected == {(r, k) for r in identifiers for k in ("valid", "test")}, "coverage")
    for row in rows:
        rid = row["id"]
        ref = strict_json(folder / (rid + ".json"))
        demand(
            row["sha256"] == ref["model_sha256"] and row["count"] == T * len(INDICES),
            "checkpoint or sample count",
        )
        demand(row["indices"] == INDICES.tolist(), "block indices")
        with np.load(folder / (rid + ".npz"), allow_pickle=False) as a:
            losses = a[row["split"] + "_nll"][INDICES]
            hits = a[row["split"] + "_hits"][INDICES]
            diff = np.abs(np.asarray(row["cpu_nll"]) - losses)
            hd = np.abs(np.asarray(row["cpu_hits"]) - hits)
            demand(float(diff.max()) == row["max_nll_gap"] and diff.max() < 0.002, "nll discrepancy")
            demand(int(hd.max()) == row["max_block_hit_gap"] and hd.max() <= 2, "hit discrepancy")
            demand(
                abs(abs(np.mean(row["cpu_nll"]) - losses.mean()) - row["mean_nll_gap"]) < 1e-11,
                "mean loss",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "checks" / "stream_replay.json")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--include-cache", action="store_true")
    args = p.parse_args()
    inputs = list(sources(args.folder))
    if args.include_cache:
        if not args.partial or args.out == ROOT / "checks" / "stream_replay.json":
            p.error("Exploratory cache tests require --partial and a distinct output file")
        inputs.extend(sorted((args.folder / "auxiliary").glob("d2048-*.tdl")))
    rows = []
    for f in inputs:
        scores = compare(f, args.folder)
        print(
            f.name, [(q["split"], q["max_nll_gap"], q["max_block_hit_gap"]) for q in scores], flush=True
        )
        rows.extend(scores)
    check_results(rows, args.folder, not args.partial)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    dump(args.out, rows)
    print(
        len(rows),
        "checks,",
        sum(q["count"] for q in rows),
        "predictions. Max block loss error",
        max(q["max_nll_gap"] for q in rows),
    )
