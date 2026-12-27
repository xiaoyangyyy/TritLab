"""Revisit the v0.5 held-combination task using ordinary FP32 neural heads."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from common import seed_all, signature, write_json

KINDS = ("cnn", "gnn", "attention")


class Encoder(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.qkv = nn.Linear(w, w * 3)
        self.out = nn.Linear(w, w)
        self.norm = nn.LayerNorm(w)
        self.ff = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w))

    def forward(self, x):
        n, t, w = x.shape
        q, k, v = self.qkv(self.norm(x)).view(n, t, 3, 4, w // 4).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(a.transpose(1, 2).reshape(n, t, w))
        return x + self.ff(x)


class Message(nn.Module):
    """Each of three nodes receives the mean of the other two on the complete graph."""

    def __init__(self, w):
        super().__init__()
        self.l = nn.Linear(2 * w, w)
        self.n = nn.LayerNorm(w)

    def forward(self, x):
        z = self.n(x)
        neigh = (z.sum(1, keepdim=True) - z) * 0.5
        return x + F.gelu(self.l(torch.cat([z, neigh], -1)))


class Convolve(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.l = nn.Conv1d(w, w, 3, padding=1)
        self.n = nn.LayerNorm(w)

    def forward(self, x):
        return x + F.gelu(self.l(self.n(x).transpose(1, 2)).transpose(1, 2))


class Head(nn.Module):
    def __init__(self, kind, nin, w=16):
        super().__init__()
        block = {"cnn": Convolve, "gnn": Message, "attention": Encoder}[kind]
        self.inp = nn.Linear(nin, w)
        self.pos = nn.Parameter(torch.randn(1, 3, w) * 0.1)
        self.mix = nn.Sequential(block(w), block(w), nn.LayerNorm(w), nn.Flatten(), nn.Linear(3 * w, 3))

    def forward(self, x):
        return self.mix(self.inp(x) + self.pos)


def features(p, k, source, space):
    tag = "full" if source == "train" and space == "all27" else source
    mask = p[tag + "_mask"]
    if space in ("latent", "all27"):
        z = p[k + "_" + source + "_h"][p[tag + "_id"]] * mask[:, :, None]
        z = z / np.sqrt(np.mean(z * z, axis=-1, keepdims=True)).clip(min=1e-5)
        return torch.from_numpy(np.concatenate([z, mask[:, :, None]], axis=-1).astype("f4"))
    a = p[k + "_" + source + "_atom"]
    return torch.from_numpy(np.stack([mask, a == 1], axis=-1).astype("f4"))


def summarize(p, pred):
    y = p["test_y"]
    held = p["held"]
    out = {}
    for name, mask in [("held", held), ("seen", ~held), ("all", np.ones_like(held))]:
        out[name] = dict(
            acc=float(np.mean(y[mask] == pred[mask])),
            false_certainty=float(np.mean(pred[mask & (y == 0)] != 0)),
            count=int(mask.sum()),
        )
    return out


def run_one(dest, p, k, space, kind, seed, num_epochs=32, batch=128):
    where = dest / f"{seed}-{k}-{space}-{kind}"
    if where.with_suffix(".json").is_file():
        return
    begin = time.perf_counter()
    seed_all(78400 + seed)
    tr = features(p, k, "train", space)
    te = features(p, k, "test", space)
    y = torch.from_numpy(p["full_y" if space == "all27" else "train_y"].astype("i8") + 1)
    model = Head(kind, tr.shape[-1])
    init = signature(torch.cat([q.flatten().detach() for q in model.parameters()]).numpy())
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    rng = np.random.default_rng(478400 + seed)
    losses = []
    for ep in range(num_epochs):
        rate = 0.003 * (0.15 + 0.85 * (1 + math.cos(math.pi * ep / num_epochs)) * 0.5)
        for group in opt.param_groups:
            group["lr"] = rate
        ids = torch.from_numpy(rng.permutation(len(tr)))
        total = 0.0
        for ix in ids.split(batch):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(tr[ix]), y[ix])
            loss.backward()
            opt.step()
            total += loss.item() * len(ix)
        losses.append(total / len(tr))
    # Fixed last step, no test selection.
    model.eval()
    with torch.inference_mode():
        pred = torch.cat([model(u).argmax(1) for u in te.split(512)]).numpy().astype("i1") - 1
    row = summarize(p, pred)
    row.update(
        kind=kind,
        encoder=k,
        space=space,
        seed=seed,
        params=sum(q.numel() for q in model.parameters()),
        n=len(tr),
        epochs=num_epochs,
        batch=batch,
        loss=losses,
        init=init,
        elapsed=time.perf_counter() - begin,
    )
    if not np.isfinite(losses).all():
        raise AssertionError("invalid losses")
    np.savez_compressed(
        where.with_suffix(".npz"),
        pred=pred,
        **{a: b.detach().numpy() for a, b in model.state_dict().items()},
    )
    write_json(where.with_suffix(".json"), row)
    print(where, round(row["held"]["acc"], 3), round(row["elapsed"], 2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(101, 121)))
    p.add_argument("--encoders", nargs="+", choices=["fp32", "t3"], default=["fp32", "t3"])
    p.add_argument(
        "--spaces", nargs="+", choices=["latent", "bits", "all27"], default=["latent", "bits", "all27"]
    )
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    dest = args.out / "reasoning"
    dest.mkdir(exist_ok=True, parents=True)
    for space in args.spaces:
        for seed in args.seeds:
            with np.load(Path("bridge") / f"{seed}.npz", allow_pickle=False) as pack:
                assert pack["held"].sum() == 1200 and len(pack["train_y"]) == 4200
                for k in args.encoders:
                    if space == "all27" and k != "fp32":
                        continue
                    for kind in args.kinds:
                        run_one(dest, pack, k, space, kind, seed)


if __name__ == "__main__":
    main()
