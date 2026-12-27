import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from nets import set_mode
from packed import decode, encode


def signature(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_json(path, data):
    p = Path(path)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(p)


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def system(device):
    return dict(
        torch=torch.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        device=str(device),
        threads=torch.get_num_threads(),
        hardware=torch.cuda.get_device_name()
        if str(device).startswith("cuda")
        else platform.processor(),
    )


def save_record(folder, model, spec, trace, idx, truth, evalfn, start, extra=None):
    """Called once the model is selected on validation alone. Run test on the decoded file."""
    base = Path(folder)
    base.mkdir(parents=True, exist_ok=True)
    arch, mode, width = spec["arch"], spec["mode"], spec["width"]
    data = {**spec, "trace": trace, "variants": {}, "metadata": extra or {}}
    variants = [(mode, mode)]
    if mode == "FP32":
        variants += [("FP16", "FP16"), ("PTQ", "T3")]
    model.eval()
    with torch.no_grad():
        for label, kind in variants:
            buf, stats = encode(model, arch, width, kind)
            (base / (label + ".tdl")).write_bytes(buf)
            frozen, _, _, _ = decode(buf)
            output = evalfn(frozen)
            guess, loss = output["pred"], output["loss"]
            if guess.shape != truth.shape or not np.isfinite(loss).all():
                raise ValueError("bad test output")
            np.savez_compressed(base / (label + ".npz"), index=idx, truth=truth.astype("u1"), **output)
            score = dict(
                acc=float(np.mean(guess == truth)),
                nll=float(loss.mean(dtype=np.float64)),
                count=len(guess),
                sha256=signature(np.frombuffer(buf, "u1")),
                **stats,
            )
            if arch == "gpt":
                score.update(bpc=score["nll"] / np.log(2), ppl=np.exp(score["nll"]))
            data["variants"][label] = score
    set_mode(model, mode)
    data["elapsed_s"] = time.perf_counter() - start
    write_json(base / "record.json", data)
    print(
        f"{base} selected={spec['best']} {mode} test={data['variants'][mode]['acc']:.4f} nll={data['variants'][mode]['nll']:.4f} {data['elapsed_s']:.2f}s",
        flush=True,
    )


def stats(logits, y):
    import torch.nn.functional as F

    z = logits.float().reshape(-1, logits.shape[-1])
    losses = F.cross_entropy(z, y.flatten(), reduction="none")
    return z.argmax(-1).to(torch.uint8), losses


def to_np(predicted, losses):
    return dict(pred=predicted.cpu().numpy(), loss=losses.cpu().numpy())
