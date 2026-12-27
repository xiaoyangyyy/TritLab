"""Aggregate by paired seed, not by reused test examples. All accuracies below are fractions."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

SEEDS = list(range(101, 107))
GRAPH_SEEDS = list(range(101, 121))
SIMPLE = ["FP32", "W8", "T3", "B1"]
CAPS = {"FP32": 28, "FP16": 40, "W8": 52, "W4": 68, "T3": 96, "B1": 112}
T = {6: 2.570581835636305, 20: 2.093024054408263}


def load_json(p):
    return json.loads(p.read_text(encoding="utf8"))


def dump(p, d):
    p.write_text(json.dumps(d, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf8")


def describe(series):
    n = len(series)
    m = statistics.mean(series)
    sd = statistics.stdev(series)
    r = T[n] * sd / math.sqrt(n)
    return dict(n=n, mean=m, sd=sd, lo=m - r, hi=m + r, values=series)


def difference(first, other):
    v = [x - y for x, y in zip(first, other, strict=True)]
    return dict(**describe(v), positive=sum(x > 0 for x in v), negative=sum(x < 0 for x in v))


def paired(records, metric, reference="FP32"):
    ref = records[reference][metric]["values"]
    for row in records.values():
        row["delta_" + metric] = difference(row[metric]["values"], ref)


def gpt_bytes(width, mode):
    # 129*d embedding and position values, 14*d norm values. Total matrix sizes 36*d*d.
    n = width
    if mode in ("FP32", "FP16"):
        return 24 + (4 if mode == "FP32" else 2) * (36 * n * n + 143 * n)

    def size(m):
        return {"W8": m, "W4": (m + 1) // 2, "T3": (m + 4) // 5, "B1": (m + 7) // 8}[mode]

    return 24 + (143 + 27) * n * 4 + 3 * sum(size(r * n * n) for r in [3, 1, 4, 4])


def digest(b):
    return hashlib.sha256(b).hexdigest()


def parse_run(p, check=True):
    record = load_json(p / "record.json")
    prog = record["arch"]
    tr = record["trace"]
    key = (lambda r: r["val_nll"]) if prog == "gpt" else (lambda r: (-r["val_acc"], r["val_nll"]))
    assert record["best"] == min(tr, key=key)["step"]
    if (p / "Cal.json").exists():
        rec = load_json(p / "Cal.json")
        calibrated_seed = rec.pop("seed")
        assert calibrated_seed == record["seed"]
        rec.update({k: record["variants"]["PTQ"][k] for k in ["zeros", "quantized", "floats"]})
        record["variants"]["Cal"] = rec
    if check:
        for label, stat in record["variants"].items():
            buf = (p / (label + ".tdl")).read_bytes()
            assert digest(buf) == stat["sha256"] and len(buf) == stat["bytes"]
            with np.load(p / (label + ".npz"), allow_pickle=False) as z:
                y = z["truth"]
                assert y.ndim == 1 and z["loss"].shape == y.shape == z["pred"].shape == z["index"].shape
                assert len(y) == stat["count"] and abs(np.mean(y == z["pred"]) - stat["acc"]) < 1e-10
                assert abs(z["loss"].mean(dtype="f8") - stat["nll"]) < 1e-10
                assert (z["loss"] >= 0).all()
                stat["test_pair"] = digest(z["index"].tobytes() + y.tobytes())
            if prog == "gpt":
                assert abs(math.exp(stat["nll"]) - stat["ppl"]) < 1e-10
                assert gpt_bytes(record["width"], "T3" if label == "PTQ" else label) == len(buf)
    return record


def combine(table, is_lm):
    result = {}
    for mode, group in table.items():
        measures = ["acc", "nll"] + (["bpc", "ppl"] if is_lm else [])
        row = {key: describe([item[key] for item in group]) for key in measures}
        for k in ["count", "width", "bytes", "quantized", "floats"]:
            assert len(set(item[k] for item in group)) == 1
            row[k] = group[0][k]
        row["zero_rate"] = statistics.mean(item["zeros"] for item in group) / max(1, row["quantized"])
        row["shrink"] = table["FP32"][0]["bytes"] / row["bytes"]
        result[mode] = row
    for metric in measures:
        paired(result, metric)
    for row in result.values():
        for metric in measures:
            row["vs_t3_" + metric] = difference(row[metric]["values"], result["T3"][metric]["values"])
    return result


def summarize(root, check=True):
    groups = {}
    csv_rows = []
    cap_table = {}
    cap_order = {}
    for folder in sorted(root.glob("*-*")):
        if not folder.is_dir() or not folder.name.startswith(("gpt-", "cnn-", "gcn-")):
            continue
        task = folder.name.split("-")[0]
        seeds = GRAPH_SEEDS if task == "gcn" else SEEDS
        table = {}
        curves = {}
        models = sorted({p.parent.name.split("-")[1] for p in folder.glob("*/record.json")})
        for seed in seeds:
            seed_meta = None
            pair = None
            for mode in models:
                rec = parse_run(folder / f"{seed}-{mode}", check)
                assert (
                    rec["arch"] == task
                    and rec["mode"] == mode
                    and rec["seed"] == seed
                    and rec["width"] == int(folder.name.split("-")[1])
                )
                sig = tuple(
                    rec["metadata"].get(k) for k in ["init", "order", "train", "validation", "test"]
                )
                if seed_meta is not None:
                    assert sig == seed_meta
                seed_meta = sig
                if task == "gpt":
                    assert rec["steps"] == 2400 and rec["batch"] == 32
                    if seed in cap_order:
                        assert cap_order[seed] == sig[1]
                    cap_order[seed] = sig[1]
                if task == "cnn":
                    assert rec["steps"] == 2200 and rec["batch"] == 250
                if task == "gcn":
                    assert rec["epochs"] == 200 and rec["budget"] == int(folder.name.split("-")[2])
                curves.setdefault(mode, []).append(rec["trace"])
                for key, stat in rec["variants"].items():
                    if check:
                        if pair is not None:
                            assert stat["test_pair"] == pair
                        pair = stat["test_pair"]
                    row = dict(group=folder.name, seed=seed, model=key, width=rec["width"], **stat)
                    table.setdefault(key, []).append(row)
                    csv_rows.append(row)
                    if task == "gpt" and CAPS.get(key) == rec["width"]:
                        cap_table.setdefault(key, []).append(row)
        if task != "gpt" or folder.name == "gpt-96-2400":
            assert set(models) == (set(SIMPLE) | ({"W4"} if task == "gpt" else set()))
            assert set(table) == set(models) | {"FP16", "PTQ"} | ({"Cal"} if task == "cnn" else set())
            groups[folder.name] = dict(
                rows=combine(table, task == "gpt"),
                curves={
                    key: [
                        {k: statistics.mean(t[j][k] for t in v) for k in t0}
                        for j, t0 in enumerate(v[0])
                    ]
                    for key, v in curves.items()
                },
            )
    assert set(groups) == {"cnn-16-2200", "gpt-96-2400", *(f"gcn-32-{b}" for b in [2, 5, 10, 20])}
    assert set(cap_table) == set(CAPS)
    for mode, width in CAPS.items():
        assert gpt_bytes(width, mode) <= 133000 < gpt_bytes(width + 4, mode)
    groups["cap"] = dict(rows=combine(cap_table, True))
    if check:
        # GCN tasks reserve nested label pools with identical validation and test nodes.
        for s in GRAPH_SEEDS:
            ids = [
                load_json(root / f"gcn-32-{b}" / f"{s}-FP32" / "record.json")["metadata"]
                for b in [2, 5, 10, 20]
            ]
            assert all(len({item[key] for item in ids}) == 1 for key in ["init", "validation", "test"])
    with (root / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = [
            "group",
            "seed",
            "model",
            "width",
            "count",
            "acc",
            "nll",
            "bpc",
            "ppl",
            "bytes",
            "quantized",
            "floats",
            "zeros",
            "sha256",
        ]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(csv_rows)
    return groups, len(csv_rows)


def logic_summary(root):
    out = {}
    all_trials = []
    for k in ("fp32", "t3"):
        for space in ("latent", "bits", "all27") if k == "fp32" else ("latent", "bits"):
            kinds = (
                ("cnn", "gnn", "attention")
                if space == "all27"
                else ("MLP", "cnn", "gnn", "attention", "rules", "boolean")
            )
            sets = {m: [] for m in kinds}
            cases = {m: np.zeros(27, dtype=np.int64) for m in kinds}
            for seed in GRAPH_SEEDS:
                with np.load(Path("bridge") / f"{seed}.npz", allow_pickle=False) as src:
                    truth = src["test_y"]
                    held = src["held"]
                    train = src["full_y" if space == "all27" else "train_y"]
                    train_rows = src["full_cases" if space == "all27" else "train_cases"]
                    code = (src["cases"].astype("i4") + 1) @ np.array([9, 3, 1])
                    train_code = (train_rows.astype("i4") + 1) @ np.array([9, 3, 1])
                    assert np.all(np.bincount(code) == 200)
                    assert np.array_equal(
                        np.maximum(np.minimum(train_rows[:, 0], train_rows[:, 1]), train_rows[:, 2]),
                        train,
                    )
                    if space == "all27":
                        assert set(np.bincount(train_code)) == {155, 156}
                    else:
                        assert (
                            len(np.unique(train_code)) == 21
                            and not np.isin(code[held], train_code).any()
                        )
                    assert len(truth) == 5400 and held.sum() == 1200 and len(train) == 4200
                    obs = src[k + "_test_atom"]
                    original = src[k + "_rules"]
                    assert np.array_equal(
                        np.maximum(np.minimum(obs[:, 0], obs[:, 1]), obs[:, 2]), original
                    )
                    assert np.array_equal(original, src[k + "_bits"])
                    answers = {
                        "MLP": src[k + ("_hidden_nn" if space == "latent" else "_bits_nn")],
                        "rules": original,
                        "boolean": src[k + "_bits"],
                    }
                    if space == "all27":
                        answers = {}
                    for kind in ("cnn", "gnn", "attention"):
                        base = root / "reasoning" / f"{seed}-{k}-{space}-{kind}"
                        rec = load_json(base.with_suffix(".json"))
                        with np.load(base.with_suffix(".npz"), allow_pickle=False) as f:
                            answers[kind] = f["pred"]
                        assert (
                            abs(np.mean(answers[kind][held] == truth[held]) - rec["held"]["acc"])
                            < 1e-10
                        )
                        assert rec["epochs"] == 32 and rec["n"] == 4200 and rec["batch"] == 128
                        if space == "all27":
                            other = load_json(root / "reasoning" / f"{seed}-{k}-latent-{kind}.json")
                            assert other["init"] == rec["init"]
                    for kind, pred in answers.items():
                        cases[kind] += np.bincount(code[pred == truth], minlength=27)
                        row = dict(
                            seen=float(np.mean(pred[~held] == truth[~held])),
                            held=float(np.mean(pred[held] == truth[held])),
                            overall=float(np.mean(pred == truth)),
                            false_certainty=float(np.mean(pred[truth == 0] != 0)),
                        )
                        sets[kind].append(row)
                        all_trials.append(dict(seed=seed, encoder=k, input=space, head=kind, **row))
            stats = {
                name: {m: describe([e[m] for e in rows]) for m in rows[0]}
                for name, rows in sets.items()
            }
            if space != "all27":
                paired(stats, "held", "MLP")
            for kind in kinds:
                stats[kind]["case_acc"] = (cases[kind] / (200 * len(GRAPH_SEEDS))).tolist()
                if space == "all27":
                    stats[kind]["coverage_gain"] = difference(
                        stats[kind]["held"]["values"], out["fp32-latent"][kind]["held"]["values"]
                    )
            out[k + "-" + space] = stats
    with (root / "reasoning.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_trials[0].keys())
        writer.writeheader()
        writer.writerows(all_trials)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--skip-audit", action="store_true")
    p.add_argument("--logic-only", action="store_true")
    p.add_argument("--no-native", action="store_true")
    args = p.parse_args()
    root = args.root
    logic = logic_summary(root)
    for key, g in logic.items():
        print(key, {k: round(v["held"]["mean"] * 100, 3) for k, v in g.items()})
    if args.logic_only:
        return
    groups, n = summarize(root, not args.skip_audit)
    for key, g in groups.items():
        metric = "ppl" if "gpt" in key or key == "cap" else "acc"
        print(key, {k: round(v[metric]["mean"], 5) for k, v in g["rows"].items()})
    data = dict(groups=groups, models=n, reason=logic)
    for stem in ["graph", "native", "speed-native", "speed-torch"]:
        if args.no_native and "native" in stem:
            continue
        data[stem] = load_json(root / "checks" / (stem + ".json"))
    dump(root / "summary.json", data)
    print("Checked", n, "files + 300 heads")


if __name__ == "__main__":
    main()
