"""Regenerate the normalized HAR feature pack from the credited UCI archive."""

import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHA = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


def prepare(raw, dest):
    if hashlib.sha256(Path(raw).read_bytes()).hexdigest() != SHA:
        raise ValueError("unexpected UCI archive")
    with ZipFile(raw) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:

        def load(sub, prefix):
            with z.open(f"UCI HAR Dataset/{sub}/{prefix}_{sub}.txt") as stream:
                return np.loadtxt(stream, dtype=float if prefix == "X" else np.int32)

        a = load("train", "X")
        b = load("test", "X")
        y = np.concatenate([load(k, "y") for k in ("train", "test")])
        subjects = np.concatenate([load(k, "subject") for k in ("train", "test")])
    if a.shape != (7352, 561) or b.shape != (2947, 561) or not np.isin(y, range(1, 7)).all():
        raise ValueError("invalid source shape")
    code = np.array([-1, 0, 1, 4, 2, 5, 3], dtype=np.int8)
    labels = code[y]
    names = np.unique(subjects[: len(a)])
    rng = np.random.default_rng(38201)

    def pool(ids, j):
        eligible = np.isin(subjects, ids) & (labels == j)
        return rng.permutation(np.flatnonzero(eligible))

    base = rng.permutation(np.concatenate([pool(names[:13], i)[:500] for i in range(4)]))
    valid = np.flatnonzero(np.isin(subjects, names[13:16]) & (labels < 4))
    sets = [pool(names[16:], j)[:200] for j in range(6)]
    history = rng.permutation(np.concatenate([q[:120] for q in sets[:4]]))
    mix = rng.permutation(np.concatenate([q[120:] if j < 4 else q for j, q in enumerate(sets)]))
    test = np.arange(len(a), len(a) + len(b))
    center = a[base].mean(0)
    scale = np.maximum(a[base].std(0), 1e-8)

    def norm(x):
        return np.rint(8 + (x - center) * (8 / 3) / scale).clip(0, 16).astype(np.uint8)

    idx = np.concatenate([base, valid, history, mix, test]).astype(np.int32)
    if len(idx) != len(set(idx)) or len(idx) != 2000 + 749 + 1200 + 2947:
        raise ValueError("invalid protocol split")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest,
        values=np.concatenate((norm(a), norm(b)))[idx],
        labels=labels[idx],
        subject=subjects[idx],
        source_row=idx,
        center=center,
        scale=scale,
    )
    print(dest, len(idx), hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "data/har.npz")
    args = p.parse_args()
    prepare(args.archive, args.out)
