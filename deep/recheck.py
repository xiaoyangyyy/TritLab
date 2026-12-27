"""Independently rerun every test prediction from the saved inference models and head weights."""

import argparse
from pathlib import Path

import numpy as np
import torch

from common import seed_all, stats, write_json
from datasets import graph_split
from graph import graph_data
from packed import load
from reasoning import Head, features
from vision_text import cnn_inputs, evaluate, gpt_inputs


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--part", choices=["all", "vision", "graph", "heads"], default="all")
    args = p.parse_args()
    seed_all(101)
    torch.set_num_threads(1)
    root = args.root
    if args.part in ("graph", "all"):
        x, a, y = graph_data()
        count = items = errors = 0
        peak = 0.0
        for path in sorted(root.glob("gcn-*/*/*.tdl")):
            yid = int(path.parent.name.split("-")[0])
            budget = int(path.parent.parent.name.split("-")[-1])
            ix = graph_split(y.numpy(), yid, budget)[-1]
            m = load(path)
            pred, loss = stats(m(x, a)[ix], y[ix])
            with np.load(path.with_suffix(".npz")) as f:
                np.testing.assert_array_equal(ix, f["index"])
                np.testing.assert_array_equal(y[ix].numpy(), f["truth"])
                errors += int((pred.numpy() != f["pred"]).sum())
                peak = max(peak, float(np.abs(loss.numpy() - f["loss"]).max()))
            count += 1
            items += len(ix)
        assert count == 480 and peak < 0.001
        result = dict(count=count, items=items, errors=errors, max_loss_difference=peak)
        write_json(root / "checks" / "recheck_graph.json", result)
        print("gcn", result, flush=True)
    if args.part in ("heads", "all"):
        count = items = errors = 0
        for s in range(101, 121):
            with np.load(Path("bridge") / f"{s}.npz") as z:
                for path in sorted((root / "reasoning").glob(f"{s}-*.npz")):
                    _, k, space, kind = path.stem.split("-")
                    inputs = features(z, k, "test", space)
                    head = Head(kind, inputs.size(-1)).eval()
                    with np.load(path) as f:
                        head.load_state_dict(
                            {key: torch.from_numpy(f[key]) for key in head.state_dict()}
                        )
                        guess = torch.cat([head(u).argmax(1) for u in inputs.split(512)]).numpy() - 1
                        errors += int((guess != f["pred"]).sum())
                    count += 1
                    items += len(inputs)
        assert count == 300 and errors <= 20
        result = dict(count=count, items=items, errors=errors)
        write_json(root / "checks" / "recheck_heads.json", result)
        print("heads", result, flush=True)
    if args.part in ("vision", "all"):
        for tag, fn, expected in [("gpt", gpt_inputs, 96), ("cnn", cnn_inputs, 42)]:
            test = fn(args.device)[2]
            rows = []
            for path in sorted(root.glob(tag + "-*/*/*.tdl")):
                m = load(path).to(args.device)
                if tag == "cnn":
                    m.to(memory_format=torch.channels_last)
                pred, loss = evaluate(tag, m, test)
                with np.load(path.with_suffix(".npz")) as f:
                    np.testing.assert_array_equal(test[1].cpu().numpy().ravel(), f["truth"])
                    delta = np.abs(loss.cpu().numpy() - f["loss"])
                    rows.append(
                        dict(
                            path=path.relative_to(root).as_posix(),
                            n=len(pred),
                            errors=int((pred.cpu().numpy() != f["pred"]).sum()),
                            max_abs=float(delta.max()),
                            mae=float(delta.mean()),
                        )
                    )
                assert rows[-1]["mae"] < 0.001
                del m, pred, loss
                if len(rows) % 25 == 0:
                    print(tag, len(rows), flush=True)
            assert len(rows) == expected, (tag, len(rows))
            result = dict(
                count=len(rows),
                items=sum(r["n"] for r in rows),
                errors=sum(r["errors"] for r in rows),
                max_abs=max(r["max_abs"] for r in rows),
                device=args.device,
            )
            write_json(root / "checks" / f"recheck_{tag}.json", dict(**result, details=rows))
            print(tag, result, flush=True)


if __name__ == "__main__":
    main()
