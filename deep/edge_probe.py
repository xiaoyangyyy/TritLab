"""Exploratory graph intervention. Keep learned weights fixed and vary both propagation operators."""

import argparse
from pathlib import Path

import numpy as np
import torch

from common import write_json
from datasets import cora, graph_split
from graph import graph_data
from packed import load
from speed import fpath

MIX = [0, 0.25, 0.5, 0.75, 1]
FORMATS = ["FP32", "FP16", "W8", "T3", "B1", "PTQ"]


@torch.inference_mode()
def probe(root):
    torch.set_num_threads(1)
    x, a, y = graph_data()
    n = len(y)
    eye = torch.sparse_coo_tensor(torch.arange(n).expand(2, -1), torch.ones(n), (n, n))
    ops = [((1 - coef) * eye + coef * a).coalesce() for coef in MIX]
    folder = root / "gcn-32-20"
    trials = []
    examples = {}
    for s in range(101, 121):
        ids = graph_split(y.numpy(), s)[-1]
        if s == 101:
            examples["ids"] = ids.astype("i4")
            examples["truth"] = y[ids].numpy().astype("u1")
            examples["degree"] = torch.bincount(a.indices()[0])[ids].numpy().astype("i4") - 1
        for mode in FORMATS:
            path = fpath(folder, s, mode)
            model = load(path)
            z = torch.stack([model(x, op)[ids] for op in ops])
            pred = z.argmax(-1)
            with np.load(path.with_suffix(".npz")) as ref:
                assert np.array_equal(pred[-1].numpy(), ref["pred"])
            trials.append(
                dict(
                    seed=s,
                    mode=mode,
                    correct=(pred == y[ids]).sum(1).tolist(),
                    changed=(pred != pred[-1]).sum(1).tolist(),
                    count=len(ids),
                )
            )
            if s == 101:
                examples[mode] = z.softmax(dim=-1).numpy()
    out = root / "checks"
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "graph_examples.npz", **examples)
    write_json(out / "graph.json", dict(mix=MIX, labels=cora()[-1], trials=trials))
    for m in FORMATS:
        rates = np.mean([r["correct"] for r in trials if r["mode"] == m], axis=0) / 10
        print(m, rates.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results"))
    probe(p.parse_args().root)
