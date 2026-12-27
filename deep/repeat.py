"""End-to-end reproduction. Writes a separate tree; does not modify the shipped results."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("rerun"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--fetch", action="store_true", help="download missing datasets and verify their digests"
    )
    p.add_argument(
        "--no-native", action="store_true", help="skip optional AVX2 timing and native decoder"
    )
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    out = args.out.resolve()
    if out == (here / "results").resolve():
        raise SystemExit("Choose a separate results directory")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )

    def run(*xs):
        cmd = [sys.executable, "-u", *map(str, xs)]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=here, env=env, check=True)

    run("datasets.py", *(["--fetch"] if args.fetch else []))
    run("tests.py")
    run("graph.py", "--out", out, "--budgets", 20, 5, 2, 10)
    run("edge_probe.py", "--root", out)
    flags = ["--device", args.device, "--out", out] + (["--capture"] if args.device == "cuda" else [])
    for width, types in [
        (96, ["FP32", "W8", "T3", "B1"]),
        (96, ["W4"]),
        (28, ["FP32"]),
        (40, ["FP32"]),
        (52, ["W8"]),
        (68, ["W4"]),
        (112, ["B1"]),
    ]:
        run("vision_text.py", "gpt", *flags, "--width", width, "--modes", *types)
    for s in [101, 103, 105]:
        run("vision_text.py", "cnn", *flags, "--seeds", s, s + 1)
    run("calibrate.py", "--root", out)
    for space in ("latent", "bits", "all27"):
        run("fastheads.py", "--device", args.device, "--out", out, "--spaces", space)
    run("speed.py", "torch", "--root", out)
    if not args.no_native:
        run("speed.py", "native", "--root", out)
        run("speed.py", "audit", "--all-seeds", "--root", out)
    run("metrics.py", "--root", out, *(["--no-native"] if args.no_native else []))
    if not args.no_native:
        run("build_ui.py", "--root", out, "--out", out / "TritLab-Deep.html")


if __name__ == "__main__":
    main()
