"""Build a compact read-only bridge from a canonical TritLab 0.5 source tree."""

import argparse
import sys
from pathlib import Path

import numpy as np


def export(v5, dest):
    sys.path.insert(0, str(v5.resolve()))
    from mind.protocol import SEEDS, transfer_data
    from mind.reason import TRUTH, observed, scenarios
    from tritlab.network import Model
    from tritlab.train import Kernel, load_split

    x, y, _ = transfer_data()
    tx, ty = load_split("tes")
    dest.mkdir(exist_ok=True, parents=True)
    for s in SEEDS:
        tr = scenarios(y, s, training=True)
        te = scenarios(ty, s, training=False)
        src = dict(
            train_id=tr[0].astype(np.uint16),
            train_mask=tr[1],
            train_y=tr[2],
            test_id=te[0].astype(np.uint16),
            test_mask=te[1],
            test_y=te[2],
            held=te[3],
            cases=te[4],
        )
        src["train_cases"] = tr[4]
        # Equal total examples, 155 or 156 per triple. Keep original seen rows where possible.
        aux = scenarios(y, s + 74000, training=False)
        rng = np.random.default_rng(s + 37000)
        more = set(rng.permutation(27)[:15])
        keep = [[], [], [], []]
        for i, combo in enumerate(TRUTH):
            ix = np.flatnonzero((tr[4] == combo).all(1))
            data = tr
            if not len(ix):
                data = aux
                ix = np.flatnonzero((aux[4] == combo).all(1))
            loc = rng.permutation(ix)[: 155 + (i in more)]
            for j, col in enumerate([0, 1, 2, 4]):
                keep[j].append(data[col][loc])
        order = rng.permutation(4200)
        for name, items in zip(["full_id", "full_mask", "full_y", "full_cases"], keep):
            src[name] = np.concatenate(items)[order]
        src["full_id"] = src["full_id"].astype("u2")
        for k in ("fp32", "t3"):
            model = Kernel(Model.read(v5 / "models" / "mind" / f"{s}-{k}.tln"))
            for name, inp, state in [("train", x, tr), ("test", tx, te)]:
                h, p = model(inp, True)[-2:]
                src[k + "_" + name + "_h"] = h.astype(np.float32)
                src[k + "_" + name + "_atom"] = observed(state[0], p.argmax(1), state[1])
            with np.load(v5 / "results" / "mind" / "rows" / f"{s}-{k}.npz") as logs:
                for key in ("hidden_nn", "bits_nn", "rules", "bits"):
                    src[k + "_" + key] = logs["logic_" + key]
                assert np.array_equal(src[k + "_test_atom"], logs["logic_observed"])
                assert np.array_equal(te[0], logs["logic_credential_ids"])
                assert np.array_equal(te[2], logs["logic_target"])
                assert np.array_equal(te[3], logs["logic_holdout"])
        np.savez_compressed(dest / f"{s}.npz", **src)
    print("Paired v0.5 features and predictions exported", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("v5", type=Path)
    p.add_argument("--dest", type=Path, default=Path("bridge"))
    args = p.parse_args()
    export(args.v5, args.dest)
