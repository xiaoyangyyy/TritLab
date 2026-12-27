"""Make, check and independently score the ten browser models on CPU."""

import argparse

from audit import run_id, strict_json
from codec import parse, slot_bytes
from cpu import Decoder
from spec import MODES, ROOT, corpus, fit_width, sha
from train import atomic, dump

CAP = 1048576


def make():
    folder = ROOT / "examples" / "1MiB"
    folder.mkdir(parents=True, exist_ok=True)
    for m in MODES:
        d = fit_width(CAP, m)
        rid = run_id(d, m, 101)
        raw = (ROOT / "runs" / "weights" / (rid + ".tdl")).read_bytes()
        full = slot_bytes(raw, CAP)
        dest = folder / (m + ".slot")
        atomic(dest, full)
        check_slot(dest, m)
        print(dest.name, len(full), "payload", len(raw))


def check_slot(dest, m):
    full = dest.read_bytes()
    d = fit_width(CAP, m)
    rid = run_id(d, m, 101)
    r = strict_json(ROOT / "runs" / (rid + ".json"))
    if parse(full, True) != (d, m, r["bytes"]) or sha(full) != r["slots"][str(CAP)] or len(full) != CAP:
        raise ValueError("invalid padded model")
    if sha(full[: r["bytes"]]) != r["model_sha256"]:
        raise ValueError("payload mismatch")
    return full


def rescore():
    data = corpus()[2]
    out = []
    for width in (96, None):
        for m in MODES:
            d = width or fit_width(CAP, m)
            rid = run_id(d, m, 101)
            ref = strict_json(ROOT / "runs" / (rid + ".json"))
            if width:
                payload = (ROOT / "runs" / "weights" / (rid + ".tdl")).read_bytes()
            else:
                payload = check_slot(ROOT / "examples" / "1MiB" / (m + ".slot"), m)
            dec = Decoder(payload)
            z = dec.evaluate(data)
            gpu = ref["score"]["test"]
            delta = abs(z["nll"] - gpu["nll"])
            acc = abs(z["acc"] - gpu["acc"])
            print(rid, round(z["ppl"], 6), "delta", delta, "accuracy gap", acc, flush=True)
            if delta > 0.0002 or acc > 0.001:
                raise ValueError("unexpected CPU deviation")
            out.append(dict(id=rid, cpu=z, gpu=gpu, nll_gap=delta, acc_gap=acc))
            del dec
    (ROOT / "checks").mkdir(exist_ok=True)
    dump(ROOT / "checks" / "cpu_replay.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rescore", action="store_true")
    a = p.parse_args()
    make()
    if a.rescore:
        rescore()
