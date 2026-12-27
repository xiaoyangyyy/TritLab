"""Compare two cross-domain and input-offset reproductions, excluding runtime metadata."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def compare(folder, repeat):
    root = ROOT / "results" / folder
    bank = ROOT / "models" / folder
    nmodels = narrays = nvalues = 0
    for f in sorted(bank.rglob("*.tln")):
        if f.read_bytes() != (repeat / "models" / f.relative_to(bank)).read_bytes():
            raise AssertionError(f)
        nmodels += 1
    if (bank / "training.json").read_bytes() != (repeat / "models/training.json").read_bytes():
        raise AssertionError("training summary mismatch")
    for path in root.glob("*.json"):
        if path.stem in ("audit", "repeat", "deploy"):
            continue
        if path.read_bytes() != (repeat / path.name).read_bytes():
            raise AssertionError(path)
    for f in root.rglob("*.npz"):
        with np.load(f) as a, np.load(repeat / f.relative_to(root)) as b:
            if set(a.files) != set(b.files):
                raise AssertionError(f)
            for k in a.files:
                x = a[k]
                y = b[k]
                if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
                    raise AssertionError((f, k))
                narrays += 1
                nvalues += x.size
    return dict(models=nmodels, arrays=narrays, values=nvalues, errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=["domain", "offset"])
    p.add_argument("repeat", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = compare(args.experiment, args.repeat)
    body = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(body + "\n", encoding="utf8", newline="\n")
    print(body)
