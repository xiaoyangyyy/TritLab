"""Post-hoc exploration. Kept separate from the original paired measurements."""

from pathlib import Path

import numpy as np

from tritlab.network import Model
from tritlab.research import save
from tritlab.train import Kernel, load_split

from .induction import induce
from .online import active_symbols, feedback_scores, knn, logistic, metrics, outcome, uniform_order
from .protocol import ENCODERS, ROOT, SEEDS, transfer_data
from .reason import TRUTH, assess, completions, observed, scenarios
from .study import estimates, scalar
from .symbols import discover, expand, model_id, normalize

F = np.float32


def nonlinear(train_x, y, test_x, seed, *, base=None):
    """One hidden tanh head, or all-layer fine tuning of the FP32 perception model.

    Adam, 60 fixed epochs. The latter takes pixels, the former takes features.
    No extra feedback or validation data are used.
    """
    rng = np.random.default_rng(61730 + seed)
    x = np.asarray(train_x, dtype=F)
    test = np.asarray(test_x, dtype=F)
    target = np.asarray(y > 0, dtype=np.int64)

    def layer(fan, n):
        return [rng.normal(0, 1 / np.sqrt(fan), (fan, n)).astype(F), np.zeros(n, dtype=F)]

    if base is not None:
        if base.kind != "fp32" or x.shape[1] != base.width:
            raise ValueError("fine tuning requires FP32 encoder and raw images")
        params = [[w.copy(), b.copy()] for w, b, _ in Kernel(base).params[:-1]]
        params.append(layer(params[-1][1].size, 2))
        x = x / 16
        test = test / 16
    else:
        params = [layer(x.shape[1], 48), layer(48, 2)]

    def forward(v):
        layers = []
        for i, (w, b) in enumerate(params):
            z = v @ w + b
            layers.append((v, z))
            if i + 1 == len(params):
                return z, layers
            v = z.clip(-1, 1) if base is not None else np.tanh(z)

    moments = [[(np.zeros_like(p), np.zeros_like(p)) for p in row] for row in params]
    step = 0
    for epoch in range(60):
        order = rng.permutation(len(y))
        for i in range(0, len(y), 32):
            t = order[i : i + 32]
            z, cache = forward(x[t])
            grad = np.exp(z - z.max(axis=1, keepdims=True))
            grad /= grad.sum(1, keepdims=True)
            grad[np.arange(len(t)), target[t]] -= 1
            grad /= len(t)
            step += 1
            alpha = (
                (0.05 + 0.95 * (1 + np.cos(np.pi * epoch / 60)) * 0.5)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            for j in reversed(range(len(params))):
                v, z = cache[j]
                if j < len(params) - 1:
                    grad *= np.abs(z) <= 1 if base is not None else (1 - np.tanh(z) ** 2)
                dw = v.T @ grad
                db = grad.sum(0)
                if j:
                    grad = grad @ params[j][0].T
                lr = 0.0008 if base is not None and j < len(params) - 1 else 0.006
                for p, g, (m, u) in zip(params[j], (dw, db), moments[j], strict=True):
                    m *= 0.9
                    m += F(0.1) * g
                    u *= 0.999
                    u += F(0.001) * g * g
                    p -= F(lr * alpha) * m / (np.sqrt(u) + F(1e-8))
    z, _ = forward(test)
    return np.tanh((z[:, 1] - z[:, 0]) * 0.5)


def additional(model, seed, train, test, trscene, tescene):
    x, y = train
    tx, ty = test
    fn = Kernel(model)
    h, p = fn(x, True)[-2:]
    th, tp = fn(tx, True)[-2:]
    # The learner sees estimated predicates on training images, and paid outcomes.
    inputs = observed(trscene[0], p.argmax(1), trscene[1])
    rule, record = induce(inputs, trscene[2])
    kb = rule.export()
    rows = np.asarray(TRUTH, dtype=np.int8)
    formal = np.array(
        [kb.infer(dict(zip(kb.inputs, row.tolist(), strict=True)))["value"] for row in rows]
    )
    if not np.array_equal(formal, rule.predict(rows)):
        raise AssertionError("inconsistent rule export")
    record.update(
        definition=kb.rules[0]["expr"],
        exact=bool(np.array_equal(formal, list(map(completions, TRUTH)))),
    )
    predictions = rule.predict(observed(tescene[0], tp.argmax(1), tescene[1]))
    held = tescene[3]
    record.update(held=assess(tescene[2][held], predictions[held]), all=assess(tescene[2], predictions))
    sig = model_id(model)
    first = discover(h[:480], sig)
    final = expand(first, h[:480], h[480:])
    matched = discover(h, sig, len(final.vectors), fixed=True)
    if len(matched.vectors) != len(final.vectors):
        raise AssertionError("capacity mismatch")
    order = uniform_order(len(h), seed)
    seen = order[:128]
    active = active_symbols(final.recognize(h)[0], order)[:128]

    def decision(book):
        return feedback_scores(
            book, book.recognize(h)[0], book.recognize(th)[0], seen, outcome(y, seed)
        )[0]

    scale = 16 if model.kind == "t3" else 1
    features = normalize(h)
    testfeat = normalize(th)
    active_y = outcome(y[active], seed)
    seen_y = outcome(y[seen], seed)
    scores = dict(
        static=decision(first),
        joint=decision(matched),
        mlp=nonlinear(h[seen] / scale, seen_y, th / scale, seed),
        shared_head=logistic(features[active], active_y, testfeat),
        shared_knn=knn(features[active], active_y, testfeat),
    )
    if model.kind == "fp32":
        scores["finetune"] = nonlinear(x[seen], seen_y, tx, seed, base=model)
    tie = np.random.default_rng(95000 + seed).permutation(len(ty))
    outcomes = {k: metrics(outcome(ty, seed), v, ty >= 8, tie) for k, v in scores.items()}
    return (
        dict(kind=model.kind, seed=seed, induction=record, outcomes=outcomes),
        {**scores, "induced": predictions},
    )


def aggregate(records, primary):
    original = {(r["seed"], r["kind"]): r["learning"]["128"] for r in primary}
    by_kind = {k: {} for k in sorted({r["kind"] for r in records})}
    for r in records:
        k, seed = r["kind"], r["seed"]
        by_kind[k][seed] = {**original[seed, k], **r["outcomes"], "induction": r["induction"]}
    means = {}
    diffs = {}
    keys = ("accuracy", "novel", "old", "fixed.utility", "natural.utility", "natural.coverage")

    def value(k, key):
        return np.array([scalar(run, key) for _, run in sorted(by_kind[k].items())], float)

    def diff(k, left, j, right, metric):
        a, b = left + "." + metric, right + "." + metric
        delta = value(k, a) - value(j, b)
        diffs[f"{k}.{left}-{j}.{right}:{metric}"] = dict(
            wins=int((delta > 0).sum()), ties=int((delta == 0).sum()), **estimates(delta)
        )

    for k, group in by_kind.items():
        means[k] = {}
        for key in (
            "induction.held.accuracy",
            "induction.all.accuracy",
            "induction.exact",
            "induction.mistakes",
        ):
            means[k][key] = estimates(value(k, key))
        for head in next(iter(group.values())):
            if head == "induction":
                continue
            for metric in keys:
                key = head + "." + metric
                means[k][key] = estimates(value(k, key))
        for metric in keys:
            for left, right in [
                ("symbols", "static"),
                ("symbols", "joint"),
                ("symbols", "mlp"),
                ("shared_knn", "knn"),
                ("query_symbols", "shared_knn"),
                ("shared_head", "head"),
                ("query_symbols", "shared_head"),
            ]:
                diff(k, left, k, right, metric)
            for left in ("symbols", "guarded"):
                for j in ("mlp", "finetune", "knn"):
                    diff(k, left, "fp32", j, metric)
    return dict(means=means, contrasts=diffs)


def supplement(folder=ROOT / "results/mind", bank=ROOT / "models/mind"):
    import json

    folder = Path(folder)
    directory = folder / "extra"
    directory.mkdir(parents=True, exist_ok=True)
    x, y, _ = transfer_data()
    test = load_split("tes")
    records = []
    for seed in SEEDS:
        train_scene = scenarios(y, seed, training=True)
        test_scene = scenarios(test[1], seed, training=False)
        for k in ENCODERS:
            m = Model.read(Path(bank) / f"{seed}-{k}.tln")
            record, raw = additional(m, seed, (x, y), test, train_scene, test_scene)
            records.append(record)
            np.savez_compressed(directory / f"{seed}-{k}.npz", **raw)
        print("exploratory group", seed, flush=True)
    main = json.loads((folder / "study.json").read_text(encoding="utf8"))["runs"]
    save(folder / "additional.json", records)
    save(folder / "supplement.json", aggregate(records, main))
