"""Study specification and training-only splits. No test data is read by encoder fitting."""

from pathlib import Path

import numpy as np

from tritlab.network import Model
from tritlab.research import save
from tritlab.train import load_split, split_indices, train

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(101, 121))
ENCODERS = ("fp32", "tw", "b1", "t3")
BUDGETS = (0, 8, 16, 32, 64, 128, 256, 512)
SPECIAL = 101
CAP = 40
RATE = 0.80
EPOCHS = 60
# The action formula is (a and b) or c. Each predicate contains 4 of the 8 known digits.
SETS = ((0, 2, 4, 6), (4, 5, 6, 7), (1, 2, 4, 7))
HOLDOUT = ((-1, 1, 0), (1, -1, 0), (0, 0, 1), (1, 1, -1), (-1, -1, -1), (0, 1, -1))
COSTS = (1, 2, 4)
TRIALS = 200


def splits():
    x, y = load_split("tra")
    tr, va = split_indices(y)
    rnd = np.random.default_rng(7103)
    by_class = [rnd.permutation(tr[y[tr] == j]) for j in range(10)]
    base = rnd.permutation(np.concatenate([arr[:210] for arr in by_class[:8]]))
    valid = va[y[va] < 8]
    transfer = [arr[210:330] if k < 8 else arr[:120] for k, arr in enumerate(by_class)]
    early = rnd.permutation(np.concatenate([a[:60] for a in transfer[:8]]))
    late = rnd.permutation(np.concatenate([a[60:] if j < 8 else a for j, a in enumerate(transfer)]))
    ids = dict(base=base, valid=valid, history=early, mix=late)
    flat = np.concatenate(list(ids.values()))
    if len(flat) != len(set(flat)) or len(flat) != 3188:
        raise ValueError("invalid or overlapping split")
    return ids, x, y


def encoder_data():
    ids, x, y = splits()
    return tuple((x[ids[k]], y[ids[k]]) for k in ("base", "valid"))


def transfer_data():
    ids, x, y = splits()
    i = np.concatenate((ids["history"], ids["mix"]))
    return x[i], y[i], i


def fit_bank(dest, seeds=SEEDS, kinds=ENCODERS, epochs=EPOCHS):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    dataset = encoder_data()
    ids, _, _ = splits()
    save(dest / "split.json", {k: v.tolist() for k, v in ids.items()})
    results = []
    for seed in seeds:
        for kind in kinds:
            r = train(kind, seed, epochs, dims=(64, 64, 32, 8), dataset=dataset)
            payload = r.model.dumps()
            if Model.loads(payload) != r.model:
                raise RuntimeError("model round trip failed")
            (dest / f"{seed}-{kind}.tln").write_bytes(payload)
            results.append(
                dict(
                    seed=seed,
                    kind=kind,
                    epochs=epochs,
                    chosen=r.best_epoch,
                    validation=r.history[r.best_epoch],
                    bytes=len(payload),
                )
            )
        print("encoder group", seed, flush=True)
    save(dest / "training.json", results)
    return results
