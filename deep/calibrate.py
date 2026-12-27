"""Post-hoc control. Use 1,024 training images without labels to update BN population statistics only."""

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import signature, to_np, write_json
from datasets import fashion
from packed import HEADER, decode, fields, targets
from vision_text import evaluate, normalized


def update_buffer(buf, net):
    # Replace only the BN running moments. Preserve the exact matrix codes and gains.
    data = bytearray(buf)
    start = HEADER.size
    layers = targets(net)
    for name, x in fields(net):
        n = x.numel()
        if name in layers:
            start += 4 * len(x) + (n + 4) // 5
        else:
            if name.endswith(("running_mean", "running_var")):
                data[start : start + 4 * n] = x.cpu().numpy().astype("<f4").tobytes()
            start += 4 * n
    if start != len(buf):
        raise ValueError("unexpected CNN length")
    data[20:24] = struct.pack("<I", zlib.crc32(data[:20] + data[24:]))
    return bytes(data)


@torch.no_grad()
def adjust(net, images):
    net.eval()
    # At each layer, see the new statistics of the previous layers, no train-mode dropout.
    for bn in (m for m in net.modules() if isinstance(m, nn.BatchNorm2d)):
        total = torch.zeros(bn.num_features, dtype=torch.float64)
        squared = total.clone()
        count = 0

        def observe(mod, ins, total=total, squared=squared):
            nonlocal count
            x = ins[0].double()
            total.add_(x.sum((0, 2, 3)))
            squared.add_((x * x).sum((0, 2, 3)))
            count += x.shape[0] * x.shape[2] * x.shape[3]

        hook = bn.register_forward_pre_hook(observe)
        for x in images.split(32):
            net(normalized(x).contiguous(memory_format=torch.channels_last))
        hook.remove()
        mean = total / count
        bn.running_mean.copy_(mean)
        bn.running_var.copy_((squared / count - mean.square()).clamp_min(0.0))


def run(root, seeds):
    torch.set_num_threads(1)
    (tr, _), _, (x, y) = fashion()
    ids = np.random.default_rng(233).permutation(len(tr))[:1024]
    images = torch.from_numpy(tr[ids])
    inp = torch.from_numpy(x), torch.from_numpy(y)
    for s in seeds:
        folder = root / "cnn-16-2200" / f"{s}-FP32"
        buf = (folder / "PTQ.tdl").read_bytes()
        net, arch, fmt, width = decode(buf)
        assert (arch, fmt, width) == ("cnn", "T3", 16)
        adjust(net, images)
        new = update_buffer(buf, net)
        restored = decode(new)[0]
        for key, param in net.state_dict().items():
            assert torch.equal(param, restored.state_dict()[key])
        out = to_np(*evaluate("cnn", restored, inp))
        (folder / "Cal.tdl").write_bytes(new)
        np.savez_compressed(
            folder / "Cal.npz", index=np.arange(len(y), dtype=np.int32), truth=y.astype("u1"), **out
        )
        stats = dict(
            acc=float(np.mean(out["pred"] == y)),
            nll=float(out["loss"].mean(dtype=np.float64)),
            bytes=len(new),
            calibration=signature(ids),
            sha256=signature(np.frombuffer(new, np.uint8)),
            seed=s,
            n_calibration=len(ids),
            count=len(y),
            method="train-only BN statistics",
        )
        write_json(folder / "Cal.json", stats)
        print(s, round(stats["acc"], 4), round(stats["nll"], 4), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(101, 107)))
    args = p.parse_args()
    run(args.root, args.seeds)
