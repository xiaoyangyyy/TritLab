"""Read the completed comparison or run one of the shipped models."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def display(a):
    data = json.loads((ROOT / "tables/results.json").read_text("utf8"))
    kind = "slot" if a.kib is not None else "width"
    key = a.kib * 1024 if kind == "slot" else a.width
    selected = [r for r in data["summary"] if r["kind"] == kind and r["level"] == key]
    if not selected:
        choices = [
            x["level"] // (1024 if kind == "slot" else 1)
            for x in data["summary"]
            if x["kind"] == kind and x["mode"] == "T3"
        ]
        raise SystemExit(f"Available {kind} values: {choices}")
    print(
        "Matched parameters" if kind == "width" else "Matched file capacity",
        key,
        "(d)" if kind == "width" else "bytes",
    )
    print(
        f"{'model':>6} {'params':>12} {'file MiB':>10} {'PPL':>8} {'other':>8} "
        f"{'train/s':>11} {'prefill/s':>11} {'KV/s':>10} {'train MiB':>11} {'KV MiB':>9}"
    )
    for m in selected:
        print(
            f"{m['mode']:>6} {m['params']:12,} {m['bytes'] / 2**20:10.3f} {m['ppl']:8.3f} {m['ood_ppl']:8.3f} "
            f"{m['train_tps']:11,.0f} {m['prefill_tps']:11,.0f} {m['decode_tps']:10,.0f} "
            f"{m['train_mem'] / 2**20:11.2f} {m['decode_mem'] / 2**20:9.2f}"
        )
    print(
        "PPL: lower is better. Other: cross-author PPL. MiB: model file or allocated CUDA arena. /s: characters per second."
    )


def find_weight(a):
    if a.file:
        return a.file
    if a.large_slot:
        return ROOT / "runs" / "slots" / "32MiB" / (a.mode + ".slot")
    if a.slot:
        return ROOT / "examples" / "1MiB" / (a.mode + ".slot")
    return ROOT / "runs/weights" / f"d0096-{a.mode}-101.tdl"


def predict(a):
    import numpy as np

    from cpu import Decoder, softmax

    model = Decoder(find_weight(a), stream=a.stream)
    text = a.prompt
    if not text or any(x not in model.letters for x in text):
        raise SystemExit(f"Use a nonempty string from the English vocabulary {model.letters!r}.")
    x = np.array([[model.letters.index(s) for s in text[-64:]]])
    p = softmax(model.forward(x)[0, -1])
    print(f"{model.mode}, d={model.d}")
    print("Top 5", [(model.letters[int(j)], round(float(p[j]), 5)) for j in np.argsort(-p)[:5]])
    if a.length:
        print(model.sample(text, a.length, a.seed, a.temperature))


def live_benchmark(a):
    from gpu import GPU
    from inference import benchmark, score
    from spec import corpus

    blob = find_weight(a).read_bytes()
    test = corpus()[2]
    gpu = GPU("integer" if a.variant in {"A4", "A8"} else "engine")
    try:
        perf = benchmark(gpu, blob, test, variant=a.variant)
        quality = score(gpu, blob, {"test": test}, variant=a.variant)["test"][0]
        print(json.dumps({"gpu": gpu.version, "score": quality, "performance": perf}, indent=2))
    finally:
        gpu.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action")
    show = sub.add_parser("show", help="read the measured tables, no GPU required")
    grp = show.add_mutually_exclusive_group()
    grp.add_argument("--width", type=int, default=1024)
    grp.add_argument("--kib", type=int, help="fixed capacity in KiB, e.g. 1024")
    test = sub.add_parser("test")
    test.add_argument("--full", action="store_true")
    make = sub.add_parser("predict", help="local NumPy CPU decoder")
    speed = sub.add_parser("benchmark", help="local CUDA measurement")
    for child in (make, speed):
        child.add_argument("--mode", choices=["FP32", "FP16", "INT8", "INT4", "T3"], default="T3")
        w = child.add_mutually_exclusive_group()
        w.add_argument("--file", type=Path, help="path to any supported local TDL1 or .slot file")
        w.add_argument(
            "--slot", action="store_true", help="load the selected 1 MiB slot instead of width 96"
        )
        w.add_argument("--large-slot", action="store_true", help="load the selected 32 MiB slot")
    make.add_argument("--prompt", default="KING:\nWhat ")
    make.add_argument("--length", type=int, default=16)
    make.add_argument("--seed", type=int, default=101)
    make.add_argument("--temperature", type=float, default=0.8)
    make.add_argument(
        "--stream", action="store_true", help="memory-map the file and unpack per projection"
    )
    speed.add_argument("--variant", choices=["main", "A8", "A4", "BLAS"], default="main")
    a = p.parse_args()
    if a.action is None:
        a = p.parse_args(["show"])
    if a.action == "show":
        display(a)
    elif a.action == "predict":
        predict(a)
    elif a.action == "benchmark":
        live_benchmark(a)
    elif a.action == "test":

        def script(*args):
            subprocess.run([sys.executable, *args], cwd=ROOT, check=True)

        if (ROOT / "SHA256SUMS").is_file():
            script("check_files.py")
        script("test_scale.py")
        if not a.full and (ROOT / "verify_snapshot.py").exists():
            script("verify_snapshot.py")
            return
        script("audit.py", *(["--full-init"] if a.full else []))
        script("verify_tables.py")
        script("verify_app.py")
    else:
        p.error("unknown action")


if __name__ == "__main__":
    main()
