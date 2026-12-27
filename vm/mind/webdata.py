"""Small browser replay payload, built from the same artifacts as the CLI."""

import base64

import numpy as np

from tritlab.network import compile_model

from .audit import demo, read
from .online import positive_classes
from .protocol import BUDGETS, ROOT, transfer_data
from .session import fingerprint


def cross_data():
    domain = ROOT / "results/domain"
    main = read(domain / "summary.json")
    additional = read(ROOT / "results/offset/summary.json")
    diagnosis = read(domain / "diagnostic.json")
    book = {}
    for task, rows in [("digits", main["digits"]), ("har", main["har"]), ("offset", additional)]:
        stats = {k: {name: v["mean"] for name, v in data.items()} for k, data in rows["means"].items()}
        pairs = {}
        for key, value in rows["contrasts"].items():
            if key.startswith("t3.") and "-fp32." in key or key.startswith("t3-fp32:action."):
                pairs[key] = [value[k] for k in ("mean", "low", "high")]
        for k, data in stats.items():
            path = ROOT / "models"
            if task == "digits":
                path = path / ("domain/digits" if k in ("int8", "t3a3") else "mind")
            elif task == "offset":
                path = path / "offset"
            else:
                path = path / "domain/har"
            data["bytes"] = (path / f"101-{k}.tln").stat().st_size
            if task != "offset":
                data["center"] = diagnosis["means"][task][k]["action.center.accuracy"]["mean"]
        book[task] = dict(stats=stats, pairs=pairs)
    return book


def browser():
    folder = ROOT / "results/mind"
    m, d, f = demo()
    data, _, _ = transfer_data()
    with np.load(folder / "rows/101-t3.npz") as raw:
        replay = {
            k: raw[k].tolist()
            for k in (
                "query_order",
                "symbol_queue",
                "feedback",
                "train_idx",
                "near",
                "accepted",
                "target",
            )
        }
    report = read(folder / "summary.json")
    study = read(folder / "study.json")["runs"]
    additional = read(folder / "additional.json")
    row = next(k for k in additional if k["kind"] == "t3" and k["seed"] == 101)
    keys = ("accuracy", "novel", "old", "fixed.utility", "natural.utility", "natural.coverage")
    heads = ("head", "knn", "symbols", "guarded", "equal24", "query_symbols", "query_head")
    curve = {
        kind: {k: [stats[f"learning.{b}.{k}.accuracy"]["mean"] for b in BUDGETS] for k in heads}
        for kind, stats in report["means"].items()
    }

    def values(record, aug):
        def metric(head, key):
            for k in key.split("."):
                head = head[k]
            return head

        return dict(
            seed=record["seed"],
            kind=record["kind"],
            action={
                k: [metric(v, key) for key in keys]
                for k, v in {**record["learning"]["128"], **aug["outcomes"]}.items()
            },
            logic={
                k: [v[s]["accuracy"] for s in ("seen", "held", "all")]
                for k, v in record["reasoning"].items()
            },
            induced=aug["induction"]["held"]["accuracy"],
            perception=record["perception"],
            discovery=record["discovery"],
        )

    runs = [values(r, e) for r, e in zip(study, additional, strict=True)]
    return dict(
        cross=cross_data(),
        model=dict(
            kind=m.kind,
            layers=[
                dict(d=layer.divisor, bias=layer.bias, w=[v for row in layer.rows for v in row])
                for layer in m.layers
            ],
        ),
        pool=base64.b64encode(data.astype(np.uint8).tobytes()).decode("ascii"),
        book=d.to_dict(),
        initial=read(folder / "initial-t3.json"),
        fingerprint=fingerprint(d),
        asm=(folder / "agent.tasm").read_text(encoding="utf8"),
        table=compile_model(m).words + len(d.vectors) * (1 + m.dims[-2]),
        induced=row["induction"],
        positive=positive_classes(101),
        budget=list(BUDGETS),
        replay=replay,
        curve=curve,
        runs=runs,
        keys=keys,
    )
