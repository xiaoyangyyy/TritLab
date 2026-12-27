"""Second modality, stricter trit activations and INT8 controls. See PROTOCOL-HAR.md."""

import hashlib
from pathlib import Path

import numpy as np

from tritlab.network import KINDS, Model
from tritlab.research import save
from tritlab.train import Kernel, load_split, train

from .online import active_symbols, auc, feedback_scores, knn, logistic, metrics, outcome, uniform_order
from .protocol import ENCODERS, ROOT, SEEDS, encoder_data, transfer_data
from .study import estimates, scalar
from .supplement import nonlinear
from .symbols import discover, expand, model_id, normalize

HAR_HASH = "8d435584b5b8a3ec1f896ecd5d9119aa79e30dacde8b7428347d9432cb5adb7b"
DOMAINS = ("digits", "har")
NEW = ("int8", "t3a3")


def har():
    path = ROOT / "data/har.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != HAR_HASH:
        raise ValueError("changed sensor data")
    with np.load(path, allow_pickle=False) as z:
        x = z["values"].astype(np.int32)
        y = z["labels"].astype(np.int32)
        g = z["subject"]
        parts = [slice(0, 2000), slice(2000, 2749), slice(2749, 3949), slice(3949, None)]
        groups = [set(g[v]) for v in parts]
        if (
            list(map(len, groups)) != [13, 3, 5, 9]
            or len(set.union(*groups)) != 30
            or len(set(z["source_row"])) != len(x)
            or (z["source_row"][:3949] >= 7352).any()
            or not np.array_equal(z["source_row"][3949:], np.arange(7352, 10299))
            or x.shape != (6896, 561)
            or x.min() < 0
            or x.max() > 16
            or not (y[:3229] < 4).all()
            or not (y[3949:] < 6).all()
            or not np.all(np.bincount(y[2749:3949]) == 200)
        ):
            raise ValueError("incorrect sensor split")
        return tuple((x[s], y[s]) for s in parts)


def path_for(kind, seed, domain, root, main):
    if domain == "digits" and kind in ENCODERS:
        return Path(main) / f"{seed}-{kind}.tln"
    return Path(root) / domain / f"{seed}-{kind}.tln"


def fit(root):
    base, valid, *_ = har()
    digits = encoder_data()
    root = Path(root)
    for d in DOMAINS:
        (root / d).mkdir(parents=True, exist_ok=True)
    records = []
    for seed in SEEDS:
        for domain in DOMAINS:
            kinds = NEW if domain == "digits" else KINDS
            for k in kinds:
                dims = (64, 64, 32, 8) if domain == "digits" else (561, 64, 32, 4)
                data = digits if domain == "digits" else (base, valid)
                run = train(k, seed, 60, dims=dims, dataset=data)
                raw = run.model.dumps()
                if Model.loads(raw) != run.model:
                    raise AssertionError("model serialization")
                path_for(k, seed, domain, root, None).write_bytes(raw)
                records.append(
                    dict(
                        kind=k,
                        seed=seed,
                        domain=domain,
                        epoch=run.best_epoch,
                        validation=run.history[run.best_epoch],
                        bytes=len(raw),
                    )
                )
        print("additional encoder group", seed, flush=True)
    save(root / "training.json", records)


def binary_outcomes(y, seed, domain):
    if domain == "digits":
        return outcome(y, seed)
    generator = np.random.default_rng(92200 + seed)
    positive = [*generator.choice(4, 2, replace=False), generator.choice([4, 5])]
    return np.where(np.isin(y, positive), 1, -1).astype(np.int8)


def measure(model, seed, domain, transfer, test):
    x, y = transfer
    tx, ty = test
    nclass = 8 if domain == "digits" else 4
    if model.dims != (x.shape[1], 64, 32, nclass):
        raise ValueError("wrong domain architecture")
    fn = Kernel(model)
    h = fn(x, True)[-2]
    th, p = fn(tx, True)[-2:]
    if model.kind == "t3a3" and not all(np.isin(v, [-1, 0, 1]).all() for v in fn(x, True)[:-1]):
        raise AssertionError("expected trit-valued hidden layers")
    old = discover(h[:480], model_id(model))
    book = expand(old, h[:480], h[480:])
    ids = book.recognize(h)[0]
    idx, _, ok = book.recognize(th)
    former, sim, before = old.recognize(th)
    order = uniform_order(len(x), seed)
    active = active_symbols(ids, order)[:128]
    seen = order[:128]
    feedback = binary_outcomes(y, seed, domain)

    def score(dictionary, train_id, test_id, pool):
        return feedback_scores(dictionary, train_id, test_id, pool, feedback)[0]

    symbols = score(book, ids, idx, seen)
    f, b = normalize(h), normalize(th)
    scale = 16 if model.kind == "t3" else 1
    predictions = dict(
        head=logistic(f[seen], feedback[seen], b),
        knn=knn(f[seen], feedback[seen], b),
        mlp=nonlinear(h[seen] / scale, feedback[seen], th / scale, seed),
        symbols=symbols,
        static=score(old, old.recognize(h)[0], former, seen),
        guarded=np.where(ok, symbols, 0.0),
        query_symbols=score(book, ids, idx, active),
        shared_knn=knn(f[active], feedback[active], b),
    )
    novel = ty >= nclass
    target = binary_outcomes(ty, seed, domain)
    tie = np.random.default_rng(95000 + seed).permutation(len(tx))
    results = {k: metrics(target, v, novel, tie) for k, v in predictions.items()}
    measures = dict(
        seed=seed,
        domain=domain,
        kind=model.kind,
        perception=float((p[~novel].argmax(1) == ty[~novel]).mean()),
        initial=book.first,
        symbols=len(book.vectors),
        auc=auc(novel, -sim),
        old_reject=float(1 - before[~novel].mean()),
        new_reject=float(1 - before[novel].mean()),
        old_after=float(1 - ok[~novel].mean()),
        new_after=float(1 - ok[novel].mean()),
        reassigned=float((idx[~novel] != former[~novel]).mean()),
        action=results,
    )
    predictions.update(
        target=target,
        feedback=feedback,
        query_order=seen,
        active=active,
        tie=tie,
        near=idx,
        accepted=ok,
        train_idx=ids,
        pred=p.argmax(1),
    )
    return measures, predictions


def aggregate(records):
    groups = {(domain, k): [] for domain in DOMAINS for k in KINDS}
    for r in records:
        groups[r["domain"], r["kind"]].append(r)
    if any([r["seed"] for r in rows] != list(SEEDS) for rows in groups.values()):
        raise ValueError("incomplete domain pairs")
    keys = [
        "perception",
        "initial",
        "symbols",
        "auc",
        "old_reject",
        "new_reject",
        "old_after",
        "new_after",
        "reassigned",
    ]
    metrics = ("accuracy", "fixed.utility", "natural.utility", "natural.coverage", "novel", "old")
    keys.extend("action." + head + "." + name for head in records[0]["action"] for name in metrics)
    result = {}
    for domain in DOMAINS:

        def series(kind, name, d=domain):
            return np.array([scalar(e, name) for e in groups[d, kind]])

        means = {k: {name: estimates(series(k, name)) for name in keys} for k in KINDS}
        contrasts = {}

        def pair(left, key1, right, key2, metric, series=series, contrasts=contrasts):
            dif = series(left, "action." + key1 + "." + metric) - series(
                right, "action." + key2 + "." + metric
            )
            contrasts[f"{left}.{key1}-{right}.{key2}:{metric}"] = dict(
                wins=int((dif > 0).sum()), ties=int((dif == 0).sum()), **estimates(dif)
            )

        for k in KINDS:
            for metric in metrics:
                if k != "fp32":
                    for head in ("symbols", "mlp", "knn", "query_symbols", "guarded", "head"):
                        pair(k, head, "fp32", head, metric)
                for head in ("static", "mlp", "knn", "head"):
                    pair(k, "symbols", k, head, metric)
                pair(k, "query_symbols", k, "symbols", metric)
                pair(k, "symbols", "fp32", "mlp", metric)
                pair(k, "symbols", "fp32", "knn", metric)
                pair(k, "query_symbols", k, "shared_knn", metric)
                if k == "t3a3":
                    pair(k, "symbols", "t3", "symbols", metric)
        result[domain] = dict(means=means, contrasts=contrasts)
    return result


def run(folder=ROOT / "results/domain", bank=ROOT / "models/domain", main=ROOT / "models/mind"):
    folder = Path(folder)
    sensor = har()
    digits = (transfer_data()[:2], load_split("tes"))
    records = []
    for d in DOMAINS:
        (folder / d).mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for domain in DOMAINS:
            for k in KINDS:
                m = Model.read(path_for(k, seed, domain, bank, main))
                if m.kind != k:
                    raise ValueError("incorrect domain model")
                inputs = digits if domain == "digits" else sensor[2:]
                scores, raw = measure(m, seed, domain, *inputs)
                records.append(scores)
                np.savez_compressed(folder / domain / f"{seed}-{k}.npz", **raw)
        print("cross-domain group", seed, flush=True)
    save(folder / "records.json", records)
    result = aggregate(records)
    save(folder / "summary.json", result)
    return result


def review(folder=ROOT / "results/domain", primary=ROOT / "results/mind"):
    from .audit import read, score_check

    folder = Path(folder)
    primary = Path(primary)
    sensors = har()
    x, dy, _ = transfer_data()
    digit_test = load_split("tes")[1]
    runs = read(folder / "records.json")
    if aggregate(runs) != read(folder / "summary.json"):
        raise AssertionError("stale domain summary")
    checked = common = 0
    for r in runs:
        domain, k, seed = r["domain"], r["kind"], r["seed"]
        file = f"{seed}-{k}.npz"
        labels, test, count = (
            (dy, digit_test, 8) if domain == "digits" else (sensors[2][1], sensors[3][1], 4)
        )
        target = binary_outcomes(test, seed, domain)
        with np.load(folder / domain / file, allow_pickle=False) as raw:
            tie = np.random.default_rng(95000 + seed).permutation(len(target))

            def eq(a, b, name=file):
                if not np.array_equal(a, b):
                    raise AssertionError("invalid domain replay " + name)

            eq(raw["target"], target)
            eq(raw["tie"], tie)
            eq(raw["feedback"], binary_outcomes(labels, seed, domain))
            order = uniform_order(len(labels), seed)
            eq(raw["query_order"], order[:128])
            eq(raw["active"], active_symbols(raw["train_idx"], order)[:128])
            eq((raw["pred"][test < count] == test[test < count]).mean(), r["perception"])
            for h, v in r["action"].items():
                score_check(raw[h], target, tie, test >= count, v)
                checked += len(test)
            if domain == "digits" and k in ENCODERS:
                with np.load(primary / "rows" / file) as a, np.load(primary / "extra" / file) as extra:
                    for head in r["action"]:
                        eq(raw[head], extra[head] if head in extra else a[head + "_128"])
                        common += 1
    return dict(models=len(runs), checked_scores=checked, matched_digit_vectors=common, errors=0)
