"""Independent PyTorch CPU implementation for forward, reverse and optimizer parity."""

import json
from pathlib import Path

import numpy as np

from spec import (
    GRADSCALE,
    MODES,
    QUANT,
    ROOT,
    H,
    L,
    T,
    V,
    corpus,
    initial,
    matrix,
    samples,
    schedule,
)


def capture(folder, d=96, batch=2, steps=30, modes=MODES):
    from codec import blob_from_training
    from gpu import GPU
    from model import Trainer

    folder.mkdir(parents=True, exist_ok=True)
    g = GPU()
    try:
        for mode in modes:
            m = Trainer(g, d, mode, seed=71, steps=steps, batch=batch).start()
            try:
                m.training_op(False)
                snap = dict(
                    x=m.input.get((batch, T), np.uint8),
                    y=m.target.get((batch, T), np.uint8),
                    logits=m.logits.get((batch, T, V)),
                    grad=m.dw.get() / GRADSCALE,
                    loss=m.loss.get().mean(),
                    d=d,
                    steps=steps,
                )
                m.optimize()
                snap["next"] = m.w.get()
                for _i in range(3):
                    m.training_op()
                g.capture(m.training_op)
                g.call("repeat", steps - 4)
                if m.step.get(1, np.int32)[0] != steps:
                    raise AssertionError("graph counter")
                snap["after"] = m.w.get()
                snap["history"] = m.log.get((steps, 2))
                snap["valid"] = m.evaluate(m.valid)["nll"]
                blob, _ = blob_from_training(m)
                (folder / f"{d}-{mode}.tdl").write_bytes(blob)
                m.evaluate(m.valid)
                snap["eval_z"] = m.logits.get((batch, T, V))
                snap["eval_x"] = m.input.get((batch, T), np.uint8)
                np.savez(folder / f"{d}-{mode}.npz", **snap)
                print(mode, "validation", snap["valid"], "last", snap["history"][-1], flush=True)
            finally:
                m.close()
    finally:
        g.close()


def hash32(a):
    a ^= a >> 16
    a *= np.uint32(0x7FEB352D)
    a ^= a >> 15
    a *= np.uint32(0x846CA68B)
    return a ^ (a >> 16)


def dropout(shape, i, step):
    seed = 71 * 1031 + i * 1000003
    val = np.array([(seed + 0x9E3779B9 * step) & 0xFFFFFFFF], np.uint32)
    r = hash32(np.arange(np.prod(shape), dtype=np.uint32) ^ hash32(val))
    return (r.reshape(shape) >= 429496730).astype(np.float32) / np.float32(0.9)


def check(folder, d=96, modes=MODES):
    import torch as t
    import torch.nn.functional as F

    from codec import dense

    t.set_num_threads(2)

    class Mixed(t.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            a, b = x.half().float(), w.half().float()
            ctx.save_for_backward(a, b)
            return a @ b.T

        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            g = dy.half().float()
            return g @ w, g.flatten(0, -2).T @ x.flatten(0, -2)

    def cast(w, mode):
        with t.no_grad():
            u = w.abs()
            if mode == "T3":
                sel = u > 0.7 * u.mean(-1, True)
                s = (u * sel).sum(-1, True) / sel.sum(-1, True).clamp_min(1)
                value = w.sign() * sel * s
            else:
                r = 7 if mode == "INT4" else 127
                s = (u.amax(-1, True) / r).clamp_min(1e-12)
                value = (w / s).round().clamp(-r, r) * s
        return value + (w - w.detach())

    def net(p, x, mode, train):
        def layer(z, key):
            w = p[key]
            if train and mode in QUANT and matrix(key):
                w = cast(w, mode)
            return F.linear(z, w) if mode == "FP32" else Mixed.apply(z, w)

        def norm(z, key):
            return F.layer_norm(z, (d,), p[key], p[key.replace("g", "b")])

        def drop(z, i):
            return z * t.from_numpy(dropout(z.shape, i, 0)) if train else z

        z = p["tok"][x] + p["pos"]
        for i in range(L):
            k = f"{i}."
            a = layer(norm(z, k + "g1"), k + "qkv")
            q, key, v = a.reshape(len(x), T, 3, H, d // H).permute(2, 0, 3, 1, 4).unbind(0)
            u = F.scaled_dot_product_attention(q, key, v, is_causal=True)
            z = z + drop(layer(u.transpose(1, 2).reshape(len(x), T, d), k + "proj"), 2 * i)
            z = z + drop(layer(F.gelu(layer(norm(z, k + "g2"), k + "up")), k + "down"), 2 * i + 1)
        return layer(norm(z, "gn"), "tok")

    results = []
    for mode in modes:
        snap = np.load(folder / f"{d}-{mode}.npz")
        p = {k: t.tensor(v, requires_grad=True) for k, v, _ in initial(d, 71)}
        x, y = [t.tensor(snap[k], dtype=t.long) for k in ("x", "y")]
        raw = corpus()[0]
        ix = samples(71, len(raw), int(snap["steps"]), len(x))[0]
        stream = raw[ix[:, None] + np.arange(T + 1)]
        np.testing.assert_array_equal(x.numpy(), stream[:, :-1])
        np.testing.assert_array_equal(y.numpy(), stream[:, 1:])
        z = net(p, x, mode, True)
        loss = F.cross_entropy(z.reshape(-1, V), y.flatten())
        (loss * GRADSCALE).backward()
        for w in p.values():
            w.grad.div_(GRADSCALE)
        grads = t.cat([w.grad.flatten() for w in p.values()]).numpy()
        diff = grads - snap["grad"]
        rel = float(np.linalg.norm(diff) / np.linalg.norm(grads))
        zmax = float(np.max(np.abs(snap["logits"] - z.detach().numpy())))
        err = float(abs(loss.item() - float(snap["loss"])))
        lr = float(schedule(d, int(snap["steps"]))[0, 0])
        norm = float(t.nn.utils.clip_grad_norm_(p.values(), 1.0))
        # First AdamW step with zero-initialized moments.
        with t.no_grad():
            for _key, param in p.items():
                if param.ndim >= 2:
                    param.mul_(1 - lr * 0.05)
                param.sub_(lr * param.grad / (param.grad.abs() + 1e-8))
            flat = t.cat([w.flatten() for w in p.values()]).numpy()
            drift = float(np.sqrt(np.mean((flat - snap["next"]) ** 2)) / lr)
            sd = {k: t.tensor(v) for k, v in dense((folder / f"{d}-{mode}.tdl").read_bytes())}
            zval = net(sd, t.tensor(snap["eval_x"], dtype=t.long), mode, False).numpy()
            ez = float(np.max(np.abs(zval - snap["eval_z"])))
        row = dict(
            d=d,
            mode=mode,
            train_logits_max=zmax,
            grad_rel_l2=rel,
            step_rms_per_lr=drift,
            loss_diff=err,
            eval_logits_max=ez,
            norm_rel=abs(norm - float(snap["history"][0, 1])) / norm,
        )
        print(row, flush=True)
        tol = 0.00008 if mode == "FP32" else 0.009
        if max(rel, zmax, err, ez, row["norm_rel"]) > tol or drift > (0.02 if mode == "FP32" else 0.10):
            raise AssertionError(row)
        results.append(row)
    if tuple(modes) == MODES:
        (folder / f"reference_{d}.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["capture", "check"])
    p.add_argument("--out", type=Path, default=ROOT / "checks")
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    a = p.parse_args()
    (capture if a.stage == "capture" else check)(a.out, a.width, modes=a.modes)
