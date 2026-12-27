"""Paired experiments and deployment equivalence checks. Python 3.11+."""

import csv
import json
import os
import platform
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

from . import rom
from .network import DEPLOY, KINDS, Model, compile_model
from .train import HASHES, ROOT, SHAPES, Kernel, load_split, scores, split_indices, train, train_valid
from .vm import VM

SEEDS = tuple(range(17, 27))
EPOCHS = 60


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(path.suffix + ".tmp")
    stage.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    stage.replace(path)


def host():
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return dict(
        cpu=cpu,
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        threads=os.getenv("OPENBLAS_NUM_THREADS", "unset"),
    )


def classify(logits, y):
    pred = logits.argmax(axis=1)
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y, pred), 1)
    f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))
    metrics = scores(logits, y)
    return dict(
        **metrics, macro_f1=float(f1.mean()), correct=int((pred == y).sum()), confusion=cm.tolist()
    ), pred


def experiment(dest=ROOT / "results", models=ROOT / "models", *, seeds=SEEDS, epochs=EPOCHS):
    dest, models = Path(dest), Path(models)
    for folder in dest, models:
        folder.mkdir(exist_ok=True, parents=True)
    dataset = train_valid()
    (_, ty), (vx, vy) = dataset
    # Nothing in train() or checkpoint selection can see the official test rows.
    _, train_y = load_split("tra")
    _, valid_ids = split_indices(train_y)
    info = dict(
        env=host(),
        seeds=list(seeds),
        shape=SHAPES,
        epochs=epochs,
        batch=128,
        lr=0.006,
        train=len(ty),
        valid=len(vy),
        validation_indices=valid_ids.tolist(),
        files=HASHES,
        selection="minimum validation cross-entropy, first tie, epochs 1..N",
        export_seed=seeds[0],
        runs={k: [] for k in KINDS},
    )
    trained = {}
    for seed in seeds:
        for kind in KINDS:
            r = train(kind, seed, epochs, dataset=dataset)
            raw = r.model.dumps()
            m = Model.loads(raw)
            valid = scores(Kernel(m)(vx), vy)
            before = r.history[r.best_epoch]
            if abs(before["loss"] - valid["loss"]) > 1e-5 or abs(before["acc"] - valid["acc"]) > 1e-6:
                raise AssertionError((kind, seed, "export changed validation metrics", before, valid))
            if seed == seeds[0]:
                (models / f"{kind}.tln").write_bytes(raw)
                if kind in DEPLOY:
                    dep = compile_model(m)
                    (models / f"{kind}.tasm").write_text(dep.source, encoding="utf8")
                    (models / f"{kind}.trm").write_bytes(rom.dumps(dep.program()))
                save(dest / f"curve-{kind}.json", r.history)
            trained[(kind, seed)] = m
            info["runs"][kind].append(
                dict(
                    seed=seed,
                    validation=valid,
                    best_epoch=r.best_epoch,
                    seconds=r.seconds,
                    bytes=len(raw),
                )
            )
            print(
                f"seed {seed:3} {kind:5} val {valid['acc']:.2%} epoch {r.best_epoch:2}  {r.seconds:.2f}s",
                flush=True,
            )
    x, y = load_split("tes")
    info["test"] = len(y)
    preds = {"label": y}
    for kind in KINDS:
        for run in info["runs"][kind]:
            m = trained[(kind, run["seed"])]
            test, pred = classify(Kernel(m)(x), y)
            run.update(test)
            preds[f"{kind}_{run['seed']}"] = pred
    with (dest / "predictions.csv").open("w", encoding="ascii", newline="") as f:
        w = csv.writer(f)
        w.writerow(preds)
        w.writerows(zip(*preds.values()))
    summary = {}
    paired = [t["acc"] for t in info["runs"]["fp32"]]
    for kind, runs in info["runs"].items():
        acc = [r["acc"] for r in runs]
        diffs = [a - b for a, b in zip(acc, paired)]
        summary[kind] = dict(
            accuracy=st.mean(acc),
            sd=st.stdev(acc) if len(acc) > 1 else 0.0,
            macro_f1=st.mean(r["macro_f1"] for r in runs),
            worst=min(acc),
            best=max(acc),
            bytes=runs[0]["bytes"],
            seconds=st.median(r["seconds"] for r in runs),
            delta_fp32=st.mean(diffs),
            wins=sum(d > 0 for d in diffs),
            ties=sum(d == 0 for d in diffs),
        )
        # Two-sided t interval over paired random initializations, 9 degrees of freedom.
        if len(acc) == 10:
            half = 2.262157 * st.stdev(diffs) / len(diffs) ** 0.5
            summary[kind]["ci_delta_seeds"] = [st.mean(diffs) - half, st.mean(diffs) + half]
    info["summary"] = summary
    save(dest / "experiment.json", info)
    print(json.dumps(summary, indent=2))
    return info


def verify_deploy(kind, *, exact=True, models=ROOT / "models", dest=ROOT / "results", count=None):
    model = Model.read(Path(models) / f"{kind}.tln")
    dep = compile_model(model)
    program = dep.program()
    stored = (Path(models) / f"{kind}.trm").read_bytes()
    if stored != rom.dumps(program):
        raise AssertionError("stale ROM")
    rom_program = rom.loads(stored)
    engines = {"fast": VM(program), "int16": VM(dep.program(binary=True), packed=True)}
    if exact:
        engines["exact"] = VM(rom_program, exact=True)
    x, y = load_split("tes")
    x, y = x[:count], y[:count]
    layers = Kernel(model)(x, True)
    correct = 0
    times = {name: 0.0 for name in engines}
    for i, row in enumerate(x.tolist()):
        expected = [a[i].tolist() for a in layers]
        if expected != model.integer_trace(row):
            raise AssertionError(("reference", i))
        pred = expected[-1].index(max(expected[-1]))
        correct += int(pred == y[i])
        for name, vm in engines.items():
            t = time.perf_counter()
            vm.reset(dict(enumerate(row))).run()
            times[name] += time.perf_counter() - t
            for layer, ((a, n), ref) in enumerate(zip(dep.regions, expected)):
                if vm.mem[a : a + n] != ref:
                    raise AssertionError((kind, i, name, layer, ref, vm.mem[a : a + n]))
            if vm.out != [pred] or vm.sticky or vm.steps != len(program.code):
                raise AssertionError((kind, i, name, vm.state()))
        if (i + 1) % 200 == 0:
            print(f"{kind} {i + 1}/{len(x)} OK", flush=True)
    result = dict(
        model=kind,
        samples=len(x),
        correct=correct,
        engines=list(engines),
        compared_layer_values_per_engine=len(x) * sum(model.dims[1:]),
        mismatches=0,
        instructions_per_sample=len(program.code),
        words=dep.words,
        rom_bytes=len(stored),
        seconds=times,
        packed_ram_bytes={name: v.mem.nbytes for name, v in engines.items() if v.packed},
    )
    if dest:
        save(Path(dest) / f"verify-{kind}.json", result)
    print(result, flush=True)
    return result
