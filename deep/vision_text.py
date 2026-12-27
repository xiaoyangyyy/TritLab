"""Fashion-MNIST CNN and causal character Transformer. Shared schedule and data inside each pair."""

import argparse
import gc
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import save_record, seed_all, signature, stats, system, to_np
from datasets import fashion, lm_windows, text_data
from nets import CONTEXT, DEFAULTS, MODES, SUPPORTED, create


def gpt_inputs(dev):
    tr, va, te, _ = text_data()

    def fixed(s):
        return tuple(torch.from_numpy(x).to(dev) for x in lm_windows(s, CONTEXT))

    return torch.from_numpy(tr).to(dev), fixed(va), fixed(te)


def cnn_inputs(dev):
    return tuple((torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)) for x, y in fashion())


def normalized(x):
    return (x.float() * (1 / 255.0) - 0.286) / 0.353


def plans(arch, train, seed, steps, batch):
    g = torch.Generator().manual_seed(seed + 87000)
    if arch == "gpt":
        return torch.randint(len(train) - CONTEXT, (steps, batch), generator=g)
    k = len(train[0])
    return torch.cat([torch.randperm(k, generator=g) for _ in range(math.ceil((steps * batch) / k))])[
        : steps * batch
    ].view(steps, batch)


def batches(arch, train, indices):
    if arch == "gpt":
        offs = torch.arange(CONTEXT + 1, device=train.device)
        for ix in indices:
            stream = train[ix[:, None] + offs[None, :]]
            yield stream[:, :-1].contiguous(), stream[:, 1:].contiguous()
    else:
        x, y = train
        for ix in indices:
            yield normalized(x[ix]).contiguous(memory_format=torch.channels_last), y[ix]


@torch.no_grad()
def evaluate(arch, net, pair, bs=32):
    net.eval()
    x, y = pair
    preds = []
    losses = []
    for k in range(0, len(x), bs):
        features = x[k : k + bs]
        if arch == "cnn":
            features = normalized(features).contiguous(memory_format=torch.channels_last)
        pred, loss = stats(net(features), y[k : k + bs])
        preds.append(pred)
        losses.append(loss)
    return torch.cat(preds), torch.cat(losses)


def cosine(step, end, warm):
    if step <= warm:
        return step / warm
    return 0.1 + 0.45 * (1 + math.cos(math.pi * (step - warm) / (end - warm)))


def run(root, arch, inputs, mode, seed, width, steps, batch, interval, dev, graph=False):
    folder = Path(root) / f"{arch}-{width}-{steps}" / f"{seed}-{mode}"
    if (folder / "record.json").is_file():
        return
    begin = time.perf_counter()
    seed_all(seed)
    train, valid, test = inputs
    order = plans(arch, train, seed, steps, batch)
    model = create(arch, mode, width)
    init = signature(torch.cat([p.detach().reshape(-1) for p in model.parameters()]).numpy())
    meta = dict(init=init, order=signature(order.numpy()), graph=graph, **system(dev))
    order = order.to(dev)
    model.to(dev)
    if arch == "cnn":
        model.to(memory_format=torch.channels_last)
    is_cuda = dev.startswith("cuda")
    peak, decay, warm = (0.0015, 0.05, 100) if arch == "gpt" else (0.003, 0.01, 80)
    warm = min(warm, max(1, steps // 5))
    lr = torch.tensor(peak / warm, device=dev)
    opt = torch.optim.AdamW(
        [
            dict(params=[p for p in model.parameters() if p.ndim >= 2], weight_decay=decay),
            dict(params=[p for p in model.parameters() if p.ndim < 2], weight_decay=0.0),
        ],
        lr=lr if graph else peak,
        betas=(0.9, 0.95) if arch == "gpt" else (0.9, 0.999),
        fused=is_cuda,
        capturable=graph,
    )
    trace = []
    winner = None

    def train_step(x, y):
        opt.zero_grad(set_to_none=True)
        z = model(x)
        loss = F.cross_entropy(z.reshape(-1, z.size(-1)), y.flatten())
        loss.backward()
        if arch == "gpt":
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss.detach()

    if graph and not is_cuda:
        raise ValueError("CUDA graph requires CUDA")
    if graph:
        capture = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
    checkpoints = set(range(interval, steps + 1, interval)) | {steps}

    def loop():
        nonlocal winner
        block_loss = torch.zeros((), device=dev)
        previous = 0
        for step, (x, y) in enumerate(batches(arch, train, order), 1):
            base = peak * cosine(step, steps, warm)
            model.train()
            if graph:
                lr.fill_(base)
                if step <= 5:
                    loss = train_step(x, y)
                else:
                    if step == 6:
                        sx, sy = x.clone(), y.clone()
                        with torch.cuda.graph(capture, stream=stream):
                            held_loss = train_step(sx, sy)
                    else:
                        sx.copy_(x)
                        sy.copy_(y)
                    capture.replay()
                    loss = held_loss
            else:
                for group in opt.param_groups:
                    group["lr"] = base
                loss = train_step(x, y)
            block_loss.add_(loss)
            if step in checkpoints:
                pred, nll = evaluate(arch, model, valid)
                row = dict(
                    step=step,
                    train_loss=block_loss.item() / (step - previous),
                    val_nll=nll.mean().item(),
                    val_acc=(pred == valid[1].flatten()).float().mean().item(),
                )
                if not np.isfinite(list(row.values())).all():
                    raise RuntimeError("nonfinite optimization result")
                trace.append(row)
                previous = step
                block_loss.zero_()
                key = (row["val_nll"],) if arch == "gpt" else (-row["val_acc"], row["val_nll"])
                if winner is None or key < winner[0]:
                    winner = key, step, {k: t.clone() for k, t in model.state_dict().items()}
                if os.environ.get("TRIT_PROGRESS"):
                    print(
                        f"{folder} {step} val {row['val_nll']:.4f} {row['val_acc']:.4f} {(time.perf_counter() - begin):.1f}s",
                        flush=True,
                    )

    if graph:
        with torch.cuda.stream(stream):
            loop()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        del capture, stream
    else:
        loop()
    opt = None
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()
    model.load_state_dict(winner[2])

    def testfn(net):
        net.to(dev)
        if arch == "cnn":
            net.to(memory_format=torch.channels_last)
        return to_np(*evaluate(arch, net, test))

    truth = test[1].flatten().cpu().numpy()
    spec = dict(
        arch=arch,
        width=width,
        mode=mode,
        seed=seed,
        batch=batch,
        steps=steps,
        interval=interval,
        best=winner[1],
    )
    idx = np.arange(len(truth), dtype=np.int32)
    if arch == "gpt":
        tr, va, _, _ = text_data()
        idx += len(tr) + len(va) + 1
    save_record(folder, model, spec, trace, idx, truth, testfn, begin, meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arch", choices=["gpt", "cnn"])
    p.add_argument("--out", default="runs")
    p.add_argument("--modes", nargs="+", choices=SUPPORTED, default=MODES)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 107)))
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--interval", type=int, default=0)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--capture", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    arch = args.arch
    width = args.width or DEFAULTS[arch]
    steps, batch, interval = (2400, 32, 200) if arch == "gpt" else (2200, 250, 220)
    inputs = (gpt_inputs if arch == "gpt" else cnn_inputs)(args.device)
    for seed in args.seeds:
        for mode in args.modes:
            run(
                args.out,
                arch,
                inputs,
                mode,
                seed,
                width,
                args.steps or steps,
                args.batch or batch,
                args.interval or interval,
                args.device,
                args.capture,
            )
            if args.device == "cuda":
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
