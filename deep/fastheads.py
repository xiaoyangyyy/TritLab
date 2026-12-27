"""Batch independent v0.5 replications without sharing parameters or gradients."""

import argparse
import gc
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import seed_all, signature, write_json
from reasoning import KINDS, Head, features, summarize


def grouped(p, x, kind):
    # Shape [independent model, example, position, channel].
    def linear(z, key):
        w = p[key + ".weight"]
        w = w.reshape(w.size(0), w.size(1), -1)
        out = torch.bmm(z.flatten(1, 2), w.transpose(1, 2))
        return out.view(*z.shape[:3], -1) + p[key + ".bias"][:, None, None, :]

    def norm(z, key):
        return (
            F.layer_norm(z, (z.size(-1),)) * p[key + ".weight"][:, None, None, :]
            + p[key + ".bias"][:, None, None, :]
        )

    x = linear(x, "inp") + p["pos"]
    b, n, t, w = x.shape
    for i in (0, 1):
        a = "mix." + str(i) + "."
        if kind == "attention":
            z = linear(norm(x, a + "norm"), a + "qkv")
            q, k, v = z.reshape(b * n, t, 3, 4, w // 4).permute(2, 0, 3, 1, 4).unbind(0)
            z = F.scaled_dot_product_attention(q, k, v)
            x = x + linear(z.transpose(1, 2).reshape(b, n, t, w), a + "out")
            x = x + linear(F.gelu(linear(norm(x, a + "ff.0"), a + "ff.1")), a + "ff.3")
        else:
            z = norm(x, a + "n")
            if kind == "gnn":
                z = torch.cat([z, (z.sum(2, keepdim=True) - z) * 0.5], -1)
            elif kind == "cnn":
                z = F.pad(z, (0, 0, 1, 1)).unfold(2, 3, 1).flatten(-2)
            else:
                raise ValueError(kind)
            x = x + F.gelu(linear(z, a + "l"))
    z = norm(x, "mix.2").reshape(b, n, 1, t * w)
    return linear(z, "mix.4").squeeze(2)


def collection(seeds, kind, nin):
    nets = []
    for s in seeds:
        seed_all(78400 + s)
        nets.append(Head(kind, nin))
    pars = {key: torch.stack([m.state_dict()[key] for m in nets]) for key in nets[0].state_dict()}
    return nets, pars


def fit(pars, kind, train, target, orders, epochs=32, batch=128, capture=True):
    dev = train.device
    p = {name: t.to(dev).detach().requires_grad_() for name, t in pars.items()}
    ids = torch.arange(train.shape[0], device=dev)[:, None]
    rate = torch.tensor(0.003, device=dev)
    opt = torch.optim.AdamW(
        list(p.values()),
        lr=rate if capture else 0.003,
        weight_decay=0.01,
        fused=dev.type == "cuda",
        capturable=capture,
    )

    def learn(index):
        opt.zero_grad(set_to_none=True)
        ix = (ids, index)
        logits = grouped(p, train[ix], kind)
        loss = (
            F.cross_entropy(logits.flatten(0, 1), target[ix].flatten(), reduction="none")
            .view(len(ids), -1)
            .mean(1)
        )
        # Sum across distinct parameter slices. No averaging across trials.
        loss.sum().backward()
        opt.step()
        return loss.detach()

    traces = []
    graphs = {}
    for epoch in range(epochs):
        lr = 0.003 * (0.15 + 0.85 * (1 + math.cos(math.pi * epoch / epochs)) * 0.5)
        rate.fill_(lr)
        if not capture:
            opt.param_groups[0]["lr"] = lr
        total = torch.zeros(len(ids), device=dev)
        for j, index in enumerate(orders[epoch].split(batch, dim=1)):
            size = index.size(1)
            if not capture or (epoch == 0 and j < 5):
                loss = learn(index)
            else:
                if size not in graphs:
                    graph = torch.cuda.CUDAGraph()
                    slot = index.contiguous().clone()
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        loss = learn(slot)
                    graphs[size] = graph, slot, loss
                graph, slot, loss = graphs[size]
                slot.copy_(index)
                graph.replay()
            total.add_(loss, alpha=size)
        traces.append(total / train.size(1))
    return {name: t.detach().cpu() for name, t in p.items()}, torch.stack(traces, dim=1).cpu().numpy()


def run(root, seeds, k, space, kind, dev, capture=True):
    dest = root / "reasoning"
    dest.mkdir(exist_ok=True, parents=True)

    def path(s):
        return dest / f"{s}-{k}-{space}-{kind}"

    if all(path(s).with_suffix(".json").exists() for s in seeds):
        return
    start = time.perf_counter()
    xs, ys, shuffle = [], [], []
    for seed in seeds:
        with np.load(Path("bridge") / f"{seed}.npz") as src:
            xs.append(features(src, k, "train", space))
            ys.append(
                torch.from_numpy(src["full_y" if space == "all27" else "train_y"].astype("i8") + 1)
            )
        rng = np.random.default_rng(478400 + seed)
        shuffle.append(np.stack([rng.permutation(len(ys[-1])) for _ in range(32)]))
    nets, pars = collection(seeds, kind, xs[0].size(-1))
    train = torch.stack(xs).to(dev)
    target = torch.stack(ys).to(dev)
    orders = torch.from_numpy(np.stack(shuffle, axis=1)).to(dev)
    del xs, ys, shuffle
    with torch.no_grad():
        raw = train[:, :32].cpu()
        assert torch.allclose(
            grouped(pars, raw, kind), torch.stack([net(x) for net, x in zip(nets, raw)]), atol=2e-5
        )
    if capture:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fitted, losses = fit(pars, kind, train, target, orders, capture=True)
        torch.cuda.current_stream().wait_stream(stream)
    else:
        fitted, losses = fit(pars, kind, train, target, orders, capture=False)
    assert np.isfinite(losses).all()
    with torch.no_grad():
        pred_check = grouped(fitted, raw, kind)
        for j, (s, net) in enumerate(zip(seeds, nets)):
            init = signature(torch.cat([q.flatten() for q in net.parameters()]).numpy())
            net.load_state_dict({key: t[j] for key, t in fitted.items()})
            net.eval()
            err = (net(raw[j]) - pred_check[j]).abs().max().item()
            if err > 5e-4:
                raise ArithmeticError("vectorized head drift")
            with np.load(Path("bridge") / f"{s}.npz") as src:
                te = features(src, k, "test", space)
                pred = torch.cat([net(u).argmax(1) for u in te.split(512)]).numpy().astype("i1") - 1
                row = summarize(src, pred)
            row.update(
                kind=kind,
                encoder=k,
                space=space,
                seed=s,
                params=sum(q.numel() for q in net.parameters()),
                n=4200,
                epochs=32,
                batch=128,
                loss=losses[j].tolist(),
                init=init,
                device=dev,
                max_logit_error_grouped=err,
                capture=capture,
            )
            where = path(s)
            np.savez_compressed(
                where.with_suffix(".npz"),
                pred=pred,
                **{a: b.numpy() for a, b in net.state_dict().items()},
            )
            write_json(where.with_suffix(".json"), row)
    print(k, space, kind, len(seeds), round(time.perf_counter() - start, 2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(101, 121)))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--no-capture", action="store_true")
    p.add_argument(
        "--spaces", nargs="+", choices=["latent", "bits", "all27"], default=["latent", "bits", "all27"]
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    for space in args.spaces:
        for k in ("fp32", "t3"):
            if space == "all27" and k != "fp32":
                continue
            for kind in KINDS:
                run(
                    args.out,
                    args.seeds,
                    k,
                    space,
                    kind,
                    args.device,
                    args.device == "cuda" and not args.no_capture,
                )
                gc.collect()
                if args.device == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
