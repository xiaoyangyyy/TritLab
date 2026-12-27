"""Paired comparisons, raw audit trail, and summaries. No automatic baseline selection."""

import json
from pathlib import Path

import numpy as np

from tritlab.network import Model
from tritlab.research import host, save
from tritlab.train import Kernel, load_split

from .online import learn, measure_discovery, positive_classes
from .protocol import ENCODERS, SEEDS, SPECIAL, splits, transfer_data
from .reason import reasoning, scenarios
from .symbols import Feedback, discover, expand, model_id


def trial(model, seed, train, test, trscene, tescene):
    x, y = train
    tx, ty = test
    fn = Kernel(model)
    h, p = fn(x, True)[-2:]
    th, tp = fn(tx, True)[-2:]
    pred = p.argmax(1)
    tpred = tp.argmax(1)
    sig = model_id(model)
    before = discover(h[:480], sig)
    book = expand(before, h[:480], h[480:])
    equal = discover(h, sig, 24, fixed=True)
    if len(equal.vectors) != 24:
        raise AssertionError("unexpected capacity in matched condition")
    inferred, logs = reasoning(trscene, tescene, h, th, pred, tpred, seed)
    action, raw = learn(h, y, th, ty, book, equal, seed)
    seen = ty < 8
    result = dict(
        seed=seed,
        kind=model.kind,
        positives=positive_classes(seed),
        perception=float((tpred[seen] == ty[seen]).mean()),
        discovery=measure_discovery(before, book, th, ty),
        reasoning=inferred,
        learning=action,
    )
    logs.update(credential_ids=tescene[0], presence=tescene[1])
    raw.update({"logic_" + k: v for k, v in logs.items()})
    raw.update(before=before.recognize(th)[0], digit=tpred)
    return result, raw, before, book, equal


def run(dest, bank, *, seeds=SEEDS, kinds=ENCODERS):
    dest, bank = Path(dest), Path(bank)
    dest.mkdir(exist_ok=True, parents=True)
    rawdir = dest / "rows"
    rawdir.mkdir(exist_ok=True)
    x, y, ids = transfer_data()
    data = x, y
    test = load_split("tes")
    if json.loads((bank / "split.json").read_text()) != {k: v.tolist() for k, v in splits()[0].items()}:
        raise ValueError("bank split does not match protocol")
    experiment = []
    for seed in seeds:
        train_scene = scenarios(y, seed, training=True)
        test_scene = scenarios(test[1], seed, training=False)
        for k in kinds:
            m = Model.read(bank / f"{seed}-{k}.tln")
            if m.kind != k or m.dims != (64, 64, 32, 8):
                raise ValueError("wrong encoder")
            result, a, before, d, control = trial(m, seed, data, test, train_scene, test_scene)
            np.savez_compressed(rawdir / f"{seed}-{k}.npz", **a)
            if seed == SPECIAL:
                save(dest / f"dictionary-{k}.json", d.to_dict())
                save(dest / f"initial-{k}.json", before.to_dict())
                take = a["query_order"][:128]
                feedback = Feedback(len(d.vectors)).update(a["train_idx"][take], a["feedback"][take])
                save(dest / f"evidence-{k}.json", feedback.to_dict())
            experiment.append(result)
        print("completed paired group", seed, flush=True)
    save(dest / "study.json", dict(env=host(), seeds=list(seeds), kinds=list(kinds), runs=experiment))
    report = summarize(experiment)
    save(dest / "summary.json", report)
    return report


def scalar(run, key):
    for k in key.split("."):
        run = run[k]
    return run


def estimates(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    result = dict(mean=mean, sd=std)
    if len(values) == 20:
        margin = 2.093024054 * std / np.sqrt(20.0)
        result.update(low=float(mean - margin), high=float(mean + margin))
    return result


def summarize(runs):
    if not runs or len({(r["kind"], r["seed"]) for r in runs}) != len(runs):
        raise ValueError("empty study or duplicate pair")
    groups = {
        k: {r["seed"]: r for r in runs if r["kind"] == k} for k in sorted({r["kind"] for r in runs})
    }
    seeds = sorted(next(iter(groups.values())))
    if any(sorted(g) != seeds for g in groups.values()):
        raise ValueError("missing pairs")
    keys = ["perception"] + ["discovery." + k for k in runs[0]["discovery"]]
    for head in runs[0]["reasoning"]:
        for subset in ("all", "seen", "held"):
            for v in ("accuracy", "false_certainty", "false_release", "known_coverage"):
                keys.append(f"reasoning.{head}.{subset}.{v}")
    for budget, heads in runs[0]["learning"].items():
        for head in heads:
            keys.extend(
                f"learning.{budget}.{head}." + v
                for v in (
                    "accuracy",
                    "old",
                    "novel",
                    "brier",
                    "fixed.utility",
                    "fixed.wrong",
                    "natural.utility",
                    "natural.wrong",
                    "natural.coverage",
                    "forced_utility",
                    "cost_sensitivity.1",
                    "cost_sensitivity.4",
                )
            )

    def values(k, key):
        return np.array([scalar(groups[k][s], key) for s in seeds], float)

    means = {k: {key: estimates(values(k, key)) for key in keys} for k in groups}
    contrasts = {}

    def contrast(id_, a, x, b, y):
        if a not in groups or b not in groups:
            return
        diff = values(a, x) - values(b, y)
        contrasts[id_] = dict(
            left=[a, x],
            right=[b, y],
            wins=int((diff > 0).sum()),
            ties=int((diff == 0).sum()),
            **estimates(diff),
        )

    for k in groups:
        if k != "fp32":
            for key in keys:
                if key.startswith("learning.") and key.split(".")[1] not in ("32", "128", "512"):
                    continue
                contrast(k + "-fp32:" + key, k, key, "fp32", key)
        for head in ("hidden_nn", "bits_nn", "closed", "bits"):
            contrast(
                f"{k}:rules-{head}",
                k,
                "reasoning.rules.held.accuracy",
                k,
                f"reasoning.{head}.held.accuracy",
            )
        for m in ("accuracy", "fixed.utility", "natural.utility", "novel"):
            for a, b in (
                ("symbols", "head"),
                ("symbols", "knn"),
                ("symbols", "equal24"),
                ("query_symbols", "symbols"),
                ("query_head", "head"),
                ("guarded", "symbols"),
            ):
                contrast(f"{k}:{a}-{b}:{m}", k, f"learning.128.{a}.{m}", k, f"learning.128.{b}.{m}")
            for head in ("symbols", "head"):
                contrast(
                    f"{k}:update-{head}:{m}",
                    k,
                    f"learning.512.{head}.{m}",
                    k,
                    f"learning.512.frozen_{head}.{m}",
                )
            contrast(
                f"{k}:full-vs-fp32-head:{m}",
                k,
                f"learning.128.guarded.{m}",
                "fp32",
                f"learning.128.head.{m}",
            )
        contrast(
            k + ":unknown-vs-forced",
            k,
            "learning.128.guarded.natural.utility",
            k,
            "learning.128.guarded.forced_utility",
        )
    return dict(seeds=seeds, means=means, contrasts=contrasts)
