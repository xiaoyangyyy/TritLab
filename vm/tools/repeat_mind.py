"""Compare an independently trained study directory with the distributed run."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def compare(results, bank):
    reference = ROOT / "results/mind"
    models = ROOT / "models/mind"
    checks = 0
    arrays = 0
    items = 0
    for src in sorted(models.glob("*.tln")):
        if src.read_bytes() != (bank / src.name).read_bytes():
            raise AssertionError(src.name)
        checks += 1
    for name in ["training.json", "split.json"]:
        if (models / name).read_bytes() != (bank / name).read_bytes():
            raise AssertionError(name)
    for name in ["summary.json", "study.json", "additional.json", "supplement.json"]:
        a = json.loads((reference / name).read_text(encoding="utf8"))
        b = json.loads((results / name).read_text(encoding="utf8"))
        if name == "study.json":
            a.pop("env")
            b.pop("env")
        if a != b:
            raise AssertionError(name)
    for folder in ("rows", "extra"):
        for src in sorted((reference / folder).glob("*.npz")):
            with (
                np.load(src, allow_pickle=False) as x,
                np.load(results / folder / src.name, allow_pickle=False) as y,
            ):
                if set(x.files) != set(y.files):
                    raise AssertionError(src.name)
                for key in x.files:
                    a = x[key]
                    b = y[key]
                    if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                        raise AssertionError((src.name, key))
                    arrays += 1
                    items += a.size
    for pattern in (
        "dictionary-*.json",
        "initial-*.json",
        "evidence-*.json",
        "agent.trm",
        "policy.json",
    ):
        for src in reference.glob(pattern):
            if src.read_bytes() != (results / src.name).read_bytes():
                raise AssertionError(src.name)
    return dict(encoders=checks, arrays=arrays, values=items, errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repeat", type=Path, help="output directory from study --refit")
    p.add_argument("--bank", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = compare(args.repeat, args.bank or args.repeat / "models")
    body = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(body + "\n", encoding="utf8", newline="\n")
    print(body)
