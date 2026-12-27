"""Cora transductive node classification. 20 labels/class or a nested smaller budget."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import save_record, seed_all, signature, stats, system, to_np
from datasets import cora, graph_split
from nets import MODES, create


def graph_data(identity=False):
    x, y, e, v, names = cora()
    x = torch.from_numpy(x).to_sparse().coalesce()
    if identity:
        e, v = np.tile(np.arange(len(y)), (2, 1)), np.ones(len(y), np.float32)
    a = torch.sparse_coo_tensor(torch.from_numpy(e), torch.from_numpy(v), (len(y), len(y))).coalesce()
    return x, a, torch.from_numpy(y)


def run(root, inputs, mode, seed, width=32, budget=20, epochs=200, identity=False):
    stem = "identity" if identity else "gcn"
    folder = Path(root) / f"{stem}-{width}-{budget}" / f"{seed}-{mode}"
    if (folder / "record.json").is_file():
        return
    start = time.perf_counter()
    seed_all(seed)
    x, a, y = inputs
    tr, va, te = graph_split(y.numpy(), seed, budget)
    model = create("gcn", mode, width)
    state = signature(torch.cat([p.detach().reshape(-1) for p in model.parameters()]).numpy())
    optim = torch.optim.Adam(
        [
            dict(params=model.up.parameters(), weight_decay=5e-4),
            dict(params=model.down.parameters(), weight_decay=0.0),
        ],
        lr=0.01,
    )
    trace = []
    winner = None
    for epoch in range(1, epochs + 1):
        model.train()
        optim.zero_grad(set_to_none=True)
        output = model(x, a)
        loss = F.cross_entropy(output[tr], y[tr])
        loss.backward()
        optim.step()
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                pred, val = stats(model(x, a)[va], y[va])
                row = dict(
                    step=epoch,
                    train_loss=float(loss.detach()),
                    val_nll=float(val.mean()),
                    val_acc=float((pred == y[va]).float().mean()),
                )
                trace.append(row)
                key = (-row["val_acc"], row["val_nll"])
                if winner is None or key < winner:
                    winner, best = key, epoch
                    saved = {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(saved)

    def test(m):
        return to_np(*stats(m(x, a)[te], y[te]))

    spec = dict(
        arch="gcn",
        width=width,
        mode=mode,
        seed=seed,
        budget=budget,
        identity=identity,
        epochs=epochs,
        best=best,
    )
    meta = dict(
        train=signature(tr), validation=signature(va), test=signature(te), init=state, **system("cpu")
    )
    save_record(folder, model, spec, trace, te.astype(np.int32), y[te].numpy(), test, start, meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs")
    p.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 121)))
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--budgets", type=int, nargs="+", default=[20])
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--identity", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    inputs = graph_data(args.identity)
    for b in args.budgets:
        for seed in args.seeds:
            for mode in args.modes:
                run(args.out, inputs, mode, seed, args.width, b, args.epochs, args.identity)


if __name__ == "__main__":
    main()
