"""Exploratory, after observing the original fixed-threshold HAR results."""

from pathlib import Path

import numpy as np

from tritlab.network import KINDS, Model
from tritlab.research import save
from tritlab.train import Kernel, load_split

from .audit import read, score_check
from .domains import DOMAINS, binary_outcomes, har, path_for
from .online import active_symbols, feedback_scores, metrics, uniform_order
from .protocol import ROOT, SEEDS, transfer_data
from .study import estimates, scalar
from .symbols import directions, discover, expand, model_id, normalize


def trial(model, seed, domain, train, test):
    x, y = train
    tx, ty = test
    fn = Kernel(model)
    raw = fn(x, True)[-2]
    h = raw.astype(float)
    th = fn(tx, True)[-2].astype(float)
    cap = 16 if model.kind == "t3" else 1
    axis = h[:480].mean(0)
    sig = model_id(model)
    center = h - axis
    ct = th - axis
    if len(directions(center[:480], 24)):
        old = discover(center[:480], sig)
        new = expand(old, center[:480], center[480:])
    else:
        # An encoder with a constant activation cannot induce directions after
        # subtraction. Retain the failed run with unknown scores for every row.
        new = None
    fixed = discover(raw, sig, 24, fixed=True)
    order = uniform_order(len(y), seed)
    labels = binary_outcomes(y, seed, domain)

    def decide(book, train_h, test_h, active=False):
        if book is None:
            return np.zeros(len(test_h))
        ids = book.recognize(train_h)[0]
        j = book.recognize(test_h)[0]
        queue = active_symbols(ids, order) if active else order
        return feedback_scores(book, ids, j, queue[:128], labels)[0]

    scores = {
        "center": decide(new, center, ct),
        "center_active": decide(new, center, ct, True),
        "fixed24": decide(fixed, raw, th.astype(raw.dtype)),
    }
    novel = ty >= (8 if domain == "digits" else 4)
    tie = np.random.default_rng(95000 + seed).permutation(len(ty))
    target = binary_outcomes(ty, seed, domain)
    results = {k: metrics(target, v, novel, tie) for k, v in scores.items()}

    def strength(data):
        return float(np.linalg.norm(normalize(data).mean(0)))

    record = dict(
        domain=domain,
        seed=seed,
        kind=model.kind,
        shared=strength(h[:480]),
        residual=strength(center[:480]),
        saturated=float((abs(h[:480]) == cap).mean()),
        directions=int(len(np.unique(normalize(h[:480]).round(9), axis=0))),
        before=new.first if new else 0,
        after=len(new.vectors) if new else 0,
        failed=not bool(new),
        fixed=len(fixed.vectors),
        action=results,
    )
    return record, scores


def aggregate(records, original):
    means = {}
    pairs = {}
    for domain in DOMAINS:
        relevant = [r for r in records if r["domain"] == domain]
        base = [r for r in original if r["domain"] == domain]
        if len(relevant) != len(base) or len(base) != len(KINDS) * len(SEEDS):
            raise ValueError("wrong record count")
        rows = {k: [] for k in KINDS}
        for r, b in zip(relevant, base, strict=True):
            if (r["kind"], r["seed"]) != (b["kind"], b["seed"]):
                raise ValueError("missing pair")
            rows[r["kind"]].append({**r, "action": {**r["action"], "symbols": b["action"]["symbols"]}})
        keys = ["shared", "residual", "saturated", "directions", "before", "after", "fixed", "failed"]
        metrics_ = ("accuracy", "fixed.utility", "novel", "old")
        keys.extend(
            "action." + h + "." + m
            for h in ("symbols", "center", "center_active", "fixed24")
            for m in metrics_
        )

        def series(k, key, data=rows):
            return np.array([scalar(r, key) for r in data[k]])

        means[domain] = {k: {key: estimates(series(k, key)) for key in keys} for k in KINDS}
        pairs[domain] = {}
        for k in KINDS:
            for h, j in (("center", "symbols"), ("fixed24", "symbols"), ("center_active", "center")):
                for metric in metrics_:
                    delta = series(k, "action." + h + "." + metric) - series(
                        k, "action." + j + "." + metric
                    )
                    pairs[domain][f"{k}.{h}-{k}.{j}:{metric}"] = estimates(delta)
            if k != "fp32":
                for h in ("center", "fixed24"):
                    for metric in metrics_:
                        key = "action." + h + "." + metric
                        pairs[domain][f"{k}.{h}-fp32.{h}:{metric}"] = estimates(
                            series(k, key) - series("fp32", key)
                        )
    return dict(means=means, contrasts=pairs)


def run(folder=ROOT / "results/domain", bank=ROOT / "models/domain", main=ROOT / "models/mind"):
    folder = Path(folder)
    sensor = har()
    datasets = {"digits": (transfer_data()[:2], load_split("tes")), "har": sensor[2:]}
    raw = folder / "diagnosis"
    raw.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in SEEDS:
        for domain, (train, test) in datasets.items():
            for k in KINDS:
                model = Model.read(path_for(k, seed, domain, bank, main))
                record, pred = trial(model, seed, domain, train, test)
                records.append(record)
                np.savez_compressed(raw / f"{domain}-{seed}-{k}.npz", **pred)
        print("diagnostic group", seed, flush=True)
    save(folder / "diagnostic-records.json", records)
    save(folder / "diagnostic.json", aggregate(records, read(folder / "records.json")))


def review(folder=ROOT / "results/domain"):
    folder = Path(folder)
    data = read(folder / "diagnostic-records.json")
    if aggregate(data, read(folder / "records.json")) != read(folder / "diagnostic.json"):
        raise AssertionError("diagnostic report mismatch")
    y = {"digits": load_split("tes")[1], "har": har()[-1][1]}
    count = 0
    for row in data:
        d, k, seed = row["domain"], row["kind"], row["seed"]
        tie = np.random.default_rng(95000 + seed).permutation(len(y[d]))
        target = binary_outcomes(y[d], seed, d)
        novel = y[d] >= (8 if d == "digits" else 4)
        with np.load(folder / "diagnosis" / f"{d}-{seed}-{k}.npz") as raw:
            for key, scores in row["action"].items():
                score_check(raw[key], target, tie, novel, scores)
                count += len(target)
    return dict(models=len(data), checked_scores=count, errors=0)
