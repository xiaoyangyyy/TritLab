"""Assemble a local, network-free reader using embedded model files from seed 101."""

import argparse
import base64
import gzip
import html
import json
from pathlib import Path

import numpy as np

from datasets import load_bytes, text_data
from metrics import CAPS, load_json


def b64(buf):
    return base64.b64encode(buf).decode("ascii")


def entry(root, arch, m):
    group = "FP32" if m in ("FP16", "PTQ", "Cal") else m
    return b64((root / arch / f"101-{group}" / (m + ".tdl")).read_bytes())


def ui_data(root):
    summary = load_json(root / "summary.json")
    summary["vocab"] = text_data()[-1]
    files = {}
    for name in ["gpt-96-2400", "cap", "cnn-16-2200"]:
        files[name] = {}
        for m in summary["groups"][name]["rows"]:
            if name == "cap" and m == "T3":
                continue
            folder = name if name != "cap" else f"gpt-{CAPS[m]}-2400"
            files[name][m] = entry(root, folder, m)
    summary["models64"] = files
    images = np.frombuffer(
        gzip.decompress(load_bytes("t10k-images-idx3-ubyte.gz")), np.uint8, offset=16
    ).reshape(10000, 784)
    labels = np.frombuffer(gzip.decompress(load_bytes("t10k-labels-idx1-ubyte.gz")), np.uint8, offset=8)
    sample = np.stack([np.flatnonzero(labels == k)[:6] for k in range(10)]).T.ravel()
    summary["photos"] = [
        dict(index=int(i), label=int(labels[i]), pixels=b64(images[i])) for i in sample
    ]
    g = summary["graph"]
    g["rates"] = {}
    for m in summary["groups"]["gcn-32-20"]["rows"]:
        rows = [r["correct"] for r in g["trials"] if r["mode"] == m]
        g["rates"][m] = (np.array(rows).mean(axis=0) / 1000).tolist()
    del g["trials"]
    with np.load(root / "checks" / "graph_examples.npz") as pack:
        g["examples"] = [
            dict(
                index=j,
                degree=int(pack["degree"][j]),
                label=int(pack["truth"][j]),
                **{m: np.round(pack[m][:, j, :].astype(np.float64), 7).tolist() for m in g["rates"]},
            )
            for j in range(50)
        ]
    with np.load(Path("bridge/101.npz")) as f:
        summary["held"] = np.unique(
            (f["cases"][f["held"]].astype("i4") + 1) @ np.array([9, 3, 1])
        ).tolist()
    summary["csv64"] = {
        "实验得分": b64((root / "scores.csv").read_bytes()),
        "组合推理": b64((root / "reasoning.csv").read_bytes()),
    }
    return summary


def build(root, dest):
    data = ui_data(root)
    page = Path("shell.html").read_text(encoding="utf8")
    parts = {
        "__STYLE__": "style.css",
        "__ENGINE__": "inference.js",
        "__VIEWS__": "views.js",
        "__LICENSE__": "data/FASHION-LICENSE",
    }
    for tag, src in parts.items():
        value = Path(src).read_text(encoding="utf8")
        if tag == "__LICENSE__":
            value = html.escape(value)
        assert page.count(tag) == 1
        page = page.replace(tag, value)
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    assert page.count("__PAYLOAD__") == 1
    page = page.replace("__PAYLOAD__", payload)
    dest.write_bytes(page.encode("utf-8"))
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("TritLab-Deep.html"))
    a = p.parse_args()
    build(a.root, a.out)
