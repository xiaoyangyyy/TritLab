"""Post-hoc sensitivity to the shared input offset, retraining each HAR seed."""

from pathlib import Path

import numpy as np

from tritlab.network import KINDS, Model
from tritlab.research import save
from tritlab.train import Kernel, train

from .audit import read, score_check
from .domains import binary_outcomes, har, measure
from .protocol import ROOT, SEEDS
from .study import estimates, scalar


def fit(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    base, valid, *_ = har()
    rows = []
    for seed in SEEDS:
        for k in KINDS:
            trained = train(k, seed, 60, dims=(561, 64, 32, 4), dataset=(base, valid), input_offset=8)
            raw = trained.model.dumps()
            decoded = Model.loads(raw)
            if decoded != trained.model:
                raise AssertionError("offset model round trip")
            accuracy = float((Kernel(decoded)(valid[0]).argmax(1) == valid[1]).mean())
            (folder / f"{seed}-{k}.tln").write_bytes(raw)
            rows.append(
                dict(
                    seed=seed,
                    kind=k,
                    epoch=trained.best_epoch,
                    validation=trained.history[trained.best_epoch],
                    exported_accuracy=accuracy,
                    bytes=len(raw),
                )
            )
        print("offset training", seed, flush=True)
    save(folder / "training.json", rows)


def saturation(model, x):
    layers = Kernel(model)(x[:480], True)[:-1]
    cap = 16 if model.kind == "t3" else 1
    return {
        f"layer{i}": dict(saturation=float((np.abs(h) == cap).mean()), unique=len(np.unique(h, axis=0)))
        for i, h in enumerate(layers, 1)
    }


def run(
    folder=ROOT / "results/offset",
    bank=ROOT / "models/offset",
    base=ROOT / "results/domain",
    ref=ROOT / "models/domain",
):
    folder = Path(folder)
    (folder / "rows").mkdir(exist_ok=True, parents=True)
    _, _, x, test = har()
    results = []
    for seed in SEEDS:
        for k in KINDS:
            name = f"{seed}-{k}"
            model = Model.read(Path(bank) / (name + ".tln"))
            old = Model.read(Path(ref) / "har" / (name + ".tln"))
            if model.kind != k or old.kind != k:
                raise ValueError("unexpected model")
            summary, pred = measure(model, seed, "har", x, test)
            summary["before"] = saturation(old, x[0])
            summary["after"] = saturation(model, x[0])
            results.append(summary)
            np.savez_compressed(folder / "rows" / (name + ".npz"), **pred)
        print("offset measurement", seed, flush=True)
    save(folder / "records.json", results)
    save(folder / "summary.json", aggregate(results, read(Path(base) / "records.json")))
    save(folder / "audit.json", review(folder, base))


def aggregate(records, baseline):
    inputs = [r for r in baseline if r["domain"] == "har"]
    paired = {}
    for r, b in zip(records, inputs, strict=True):
        id_ = (r["seed"], r["kind"])
        if id_ != (b["seed"], b["kind"]) or id_ in paired:
            raise AssertionError("unmatched HAR data")
        paired[id_] = (r, b)

    def values(k, key, index=0):
        return np.array([scalar(paired[j, k][index], key) for j in SEEDS], dtype=float)

    scores = ["perception", "symbols", "initial", "auc"]
    scores.extend(
        "action." + h + "." + v
        for h in records[0]["action"]
        for v in ("accuracy", "novel", "old", "fixed.utility", "natural.utility", "natural.coverage")
    )
    diag = [
        f"{p}.{layer}.{q}"
        for p in ("before", "after")
        for layer in ("layer1", "layer2")
        for q in ("saturation", "unique")
    ]
    means = {k: {key: estimates(values(k, key)) for key in scores + diag} for k in KINDS}
    contrasts = {}
    for k in KINDS:
        for key in scores:
            now = values(k, key)
            contrasts[f"{k}-original:{key}"] = estimates(now - values(k, key, 1))
            if k != "fp32":
                contrasts[f"{k}-fp32:{key}"] = estimates(now - values("fp32", key))
        for h in ("static", "mlp", "knn"):
            contrasts[f"{k}.symbols-{h}"] = estimates(
                values(k, "action.symbols.accuracy") - values(k, "action." + h + ".accuracy")
            )
    return dict(means=means, contrasts=contrasts)


def review(folder=ROOT / "results/offset", base=ROOT / "results/domain"):
    folder = Path(folder)
    records = read(folder / "records.json")
    if read(folder / "summary.json") != aggregate(records, read(Path(base) / "records.json")):
        raise AssertionError("offset statistics mismatch")
    _, _, transfer, test = har()
    count = 0
    for r in records:
        seed = r["seed"]
        name = f"{seed}-{r['kind']}.npz"
        with np.load(folder / "rows" / name) as a, np.load(Path(base) / "har" / name) as b:
            for key in ("target", "feedback", "tie", "query_order"):
                if not np.array_equal(a[key], b[key]):
                    raise AssertionError("offset and baseline disagree on inputs")
            if not np.array_equal(a["feedback"], binary_outcomes(transfer[1], seed, "har")):
                raise AssertionError("unpaired learner")
            for head, record in r["action"].items():
                score_check(
                    a[head], binary_outcomes(test[1], seed, "har"), a["tie"], test[1] >= 4, record
                )
                count += len(test[1])
    return dict(models=len(records), checked_scores=count, errors=0)
