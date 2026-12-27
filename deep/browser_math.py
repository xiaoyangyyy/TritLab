"""Run the JavaScript inference engine under Node, compare logits against PyTorch CPU."""

import argparse
import base64
import gzip
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from common import write_json
from datasets import load_bytes, text_data
from metrics import CAPS
from packed import load
from vision_text import normalized


def check(root):
    torch.set_num_threads(1)
    chars = text_data()[-1]
    prompts = [
        "The king",
        "To be",
        "Where is my",
        "I have a",
        "The night is",
        "A",
        "\n",
        "The day is the night, and the new day is yet to come.",
        "a" * 64,
    ]
    raw = np.frombuffer(
        gzip.decompress(load_bytes("t10k-images-idx3-ubyte.gz")), np.uint8, offset=16
    ).reshape(-1, 784)
    y = np.frombuffer(gzip.decompress(load_bytes("t10k-labels-idx1-ubyte.gz")), np.uint8, offset=8)
    idx = np.stack([np.flatnonzero(y == k)[:6] for k in range(10)]).T.ravel()
    assert len(idx) == 60
    # Unmodified images for all six rows, plus artificial occlusions.
    photos = np.vstack([raw[idx], raw[idx[:12]], raw[idx[:12]], raw[idx[:12]]])
    for j, n in enumerate([1, 10, 28]):
        photos[60 + j * 12 : 72 + j * 12, -28 * n :] = 0
    tests = {}
    for tag, models in [
        ("cnn-16-2200", ["FP32", "W8", "B1", "T3", "PTQ", "Cal", "FP16"]),
        ("gpt-96-2400", ["FP32", "W8", "W4", "B1", "T3", "PTQ", "FP16"]),
        ("cap", CAPS),
    ]:
        for mode in models:
            folder = tag if tag != "cap" else f"gpt-{CAPS[mode]}-2400"
            sub = "FP32" if mode in ["PTQ", "Cal", "FP16"] else mode
            path = root / folder / ("101-" + sub) / (mode + ".tdl")
            tests[folder + "-" + mode] = str(path)
    case = dict(
        paths=tests,
        text=[[chars.index(c) for c in s] for s in prompts],
        images=[base64.b64encode(x.tobytes()).decode("ascii") for x in photos],
    )
    js = """
const net=require('./inference.js'),fs=require('fs');
const input=JSON.parse(fs.readFileSync(0,'utf8')),output={};
for (const [key,fn] of Object.entries(input.paths)) {
 const m=net.read64(fs.readFileSync(fn).toString('base64'));
 output[key]=m.arch==='gpt' ? input.text.map(q=>Array.from(net.gpt(m,q))) :
 input.images.map(p=>Array.from(net.cnn(m,net.bytes(p))));
}
process.stdout.write(JSON.stringify(output));
"""
    observed = json.loads(
        subprocess.run(
            ["node", "-e", js], input=json.dumps(case), capture_output=True, text=True, check=True
        ).stdout
    )
    out = {}
    with torch.inference_mode():
        for k, p in tests.items():
            model = load(p)
            if k.startswith("gpt"):
                actual = torch.stack(
                    [model(torch.tensor([ids]))[0, -1] for ids in case["text"]]
                ).numpy()
            else:
                x = normalized(torch.from_numpy(photos.reshape(-1, 1, 28, 28)))
                actual = model(x).numpy()
            a = np.asarray(observed[k])
            assert a.shape == actual.shape
            err = float(np.max(np.abs(a - actual)))
            mismatches = int((a.argmax(1) != actual.argmax(1)).sum())
            out[k] = dict(
                items=len(a), logits=int(a.size), max_abs_error=err, top1_disagreements=mismatches
            )
            if err > 3e-4 or mismatches:
                raise AssertionError((k, out[k]))
    write_json(root / "checks" / "js.json", out)
    print(
        "JS verification",
        len(out),
        sum(r["logits"] for r in out.values()),
        "logits, largest error",
        max(r["max_abs_error"] for r in out.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results"))
    check(p.parse_args().root)
