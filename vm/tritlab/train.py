"""NumPy-only optimizer, reproducible Optdigits loader, and reference kernels."""

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .network import DEPLOY, INPUT_SCALE, KINDS, TERNARY, Layer, Model, activation_scale

ROOT = Path(__file__).resolve().parents[1]
SHAPES = (64, 64, 32, 10)
F = np.float32
LOGIT_SCALE = F(3.0)
HASHES = {
    "tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    "tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
}


def load_split(part):
    raw = (ROOT / "data" / f"optdigits.{part}").read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[part]:
        raise ValueError(f"dataset check failed for {part}")
    a = np.loadtxt(raw.splitlines(), dtype=np.int32, delimiter=",")
    return np.ascontiguousarray(a[:, :-1]), a[:, -1].copy()


def split_indices(y):
    rng = np.random.default_rng(20261226)
    valid = np.concatenate(
        [rng.permutation(np.flatnonzero(y == c))[: int(round((y == c).sum() * 0.1))] for c in range(10)]
    )
    return np.setdiff1d(np.arange(len(y)), valid), np.sort(valid)


def train_valid():
    x, y = load_split("tra")
    t, v = split_indices(y)
    return (x[t], y[t]), (x[v], y[v])


def round_away(x):
    return np.copysign(np.floor(np.abs(x) + F(0.5)), x)


def divisor(kind, fan):
    if kind == "fp32":
        return 1
    if kind == "int8":
        return max(1, round(fan**0.5 * 32))
    return max(1, round(fan**0.5 * (1 if kind == "b1" else 0.72)))


def project(kind, w, b, q):
    d = divisor(kind, w.shape[0])
    if kind == "fp32":
        return w, b, d
    if kind == "b1":
        u = np.where(w >= 0, F(1), F(-1))
    else:
        bound = 127 if kind == "int8" else 1
        u = round_away(w * d).clip(-bound, bound)
    if kind in DEPLOY:
        b = round_away(b * (q * d)).clip(-32768, 32767)
    return u, b, d


def export(kind, params):
    layers = []
    q = INPUT_SCALE
    for w, b in params:
        u, v, d = project(kind, w, b, q)
        wt = u.T.astype(F if kind == "fp32" else np.int32)
        bt = v.astype(np.int32 if kind in DEPLOY else F)
        layers.append(Layer(tuple(map(tuple, wt.tolist())), tuple(bt.tolist()), d))
        q = activation_scale(kind)
    return Model(kind, params[0][0].shape[0], tuple(layers))


class Kernel:
    """Decoded inference. FP32 GEMM for W-only models, int32 for T3 / T3A3."""

    def __init__(self, model):
        self.kind = model.kind
        self.integer = model.kind in DEPLOY
        self.cap = activation_scale(model.kind)
        self.params = []
        for layer in model.layers:
            dtype = np.int32 if self.integer else F
            u = np.array(layer.rows, dtype=dtype).T.copy()
            self.params.append(
                (
                    u if self.integer else u / F(layer.divisor),
                    np.array(layer.bias, dtype=dtype),
                    layer.divisor,
                )
            )

    def __call__(self, x, trace=False):
        layers = []
        q = INPUT_SCALE
        v = np.asarray(x, dtype=np.int32) if self.integer else np.asarray(x, dtype=F) / F(q)
        for i, (w, b, d) in enumerate(self.params):
            z = v @ w + b
            if i + 1 == len(self.params):
                if trace:
                    return layers + [z]
                return z.astype(F) * (LOGIT_SCALE / F(d * q)) if self.integer else z * LOGIT_SCALE
            if self.integer:
                # All products and reductions in this path are integer operations.
                den = q * d
                v = (np.sign(z) * ((np.abs(z) * self.cap + den // 2) // den)).clip(-self.cap, self.cap)
                q = self.cap
            else:
                v = z.clip(-1, 1)
            if trace:
                layers.append(v)


def scores(z, y):
    h = z - z.max(axis=1, keepdims=True)
    loss = (np.log(np.exp(h).sum(axis=1)) - h[np.arange(len(y)), y]).mean()
    return {"acc": float(np.mean(z.argmax(axis=1) == y)), "loss": float(loss)}


def forward(kind, params, x, mix):
    """Progressively replace continuous values by quantized forward values."""
    quant = kind in DEPLOY
    cap = activation_scale(kind)
    v = x
    q = INPUT_SCALE
    cache = []
    for i, (w, b) in enumerate(params):
        u, t, d = project(kind, w, b, q)
        full = mix == 1 and quant
        if full:
            # Integer-valued FP32 sums are exact for the specified small networks.
            raw = round_away(v * q) @ u + t
            z = raw / F(q * d)
        else:
            real = t / F(q * d) if quant else t
            eff = (F(1) - mix) * w + mix * (u / F(d))
            z = v @ eff + ((F(1) - mix) * b + mix * real)
        cache.append((v, z, u / F(d) if full else eff))
        if i == len(params) - 1:
            return z * LOGIT_SCALE, cache
        v = z.clip(-1, 1)
        if quant:
            if full:
                den = q * d
                v = (np.sign(raw) * np.floor((np.abs(raw) * cap + den // 2) / den)).clip(
                    -cap, cap
                ) / cap
            else:
                v = (F(1) - mix) * v + mix * round_away(v * cap) / cap
            q = cap


def gradients(z, y, cache):
    prob = np.exp(z - z.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    prob[np.arange(len(y)), y] -= 1
    delta = prob * (LOGIT_SCALE / F(len(y)))
    grads = []
    for i in reversed(range(len(cache))):
        v, pre, w = cache[i]
        if i < len(cache) - 1:
            # Straight-through estimator through rounding, mask for hardtanh.
            delta *= np.abs(pre) <= 1
        grads.append((v.T @ delta, delta.sum(axis=0)))
        if i:
            delta = delta @ w.T
    return grads[::-1]


@dataclass
class Run:
    model: Model
    history: list
    best_epoch: int
    seconds: float


def train(
    kind,
    seed=17,
    epochs=60,
    *,
    dims=SHAPES,
    batch=128,
    lr=0.006,
    dataset=None,
    progress=None,
    input_offset=0,
):
    """Test data is never loaded by the training loop."""
    if (
        type(input_offset) is not int
        or not 0 <= input_offset <= INPUT_SCALE
        or kind not in KINDS
        or epochs < 1
        or batch < 1
        or not 0 < lr <= 1
        or len(dims) < 2
        or min(dims) < 1
    ):
        raise ValueError("invalid training configuration")
    (tx, ty), (vx, vy) = dataset if dataset is not None else train_valid()
    for x, y in ((tx, ty), (vx, vy)):
        if (
            x.ndim != 2
            or x.shape[1] != dims[0]
            or y.shape != (len(x),)
            or not len(x)
            or x.max() > 16
            or x.min() < 0
            or not np.issubdtype(x.dtype, np.integer)
            or not np.issubdtype(y.dtype, np.integer)
            or y.max() >= dims[-1]
            or y.min() < 0
        ):
            raise ValueError("invalid training data")
    start = time.perf_counter()
    trainx = (tx.astype(F) - F(input_offset)) / INPUT_SCALE
    validx = (vx.astype(F) - F(input_offset)) / INPUT_SCALE
    rng = np.random.default_rng(seed)
    params = [
        (rng.normal(0, 1 / np.sqrt(a), (a, b)).astype(F), np.zeros(b, dtype=F))
        for a, b in zip(dims, dims[1:])
    ]
    moments = [(np.zeros_like(p), np.zeros_like(p)) for pair in params for p in pair]
    step = 0
    best = None
    hist = []
    for epoch in range(epochs + 1):
        # Epoch zero is the untrained lattice, not an eligible checkpoint.
        mix = F(min(1.0, epoch / max(1, epochs * 0.45)))
        if epoch:
            rate = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * (epoch - 1) / epochs)))
            order = rng.permutation(len(ty))
            for i in range(0, len(order), batch):
                idx = order[i : i + batch]
                z, c = forward(kind, params, trainx[idx], mix)
                grad = gradients(z, ty[idx], c)
                step += 1
                alpha = F(rate * (1 - 0.999**step) ** 0.5 / (1 - 0.9**step))
                for k, (ps, gs) in enumerate(zip(params, grad)):
                    for j, (p, g) in enumerate(zip(ps, gs)):
                        m, v = moments[2 * k + j]
                        m *= F(0.9)
                        m += F(0.1) * g
                        v *= F(0.999)
                        v += F(0.001) * g * g
                        p -= alpha * m / (np.sqrt(v) + F(1e-8))
                    if kind in TERNARY or kind == "b1":
                        bound = 1.5 / divisor(kind, ps[0].shape[0])
                        np.clip(ps[0], -bound, bound, out=ps[0])
        z, _ = forward(kind, params, validx, F(1))
        metric = scores(z, vy)
        hist.append(dict(epoch=epoch, **metric))
        if epoch and (best is None or metric["loss"] < best[0]):
            best = (metric["loss"], epoch, [(w.copy(), b.copy()) for w, b in params])
        if progress:
            progress(hist[-1])
    model = export(kind, best[2])
    if input_offset:
        model = fold_offset(model, input_offset)
    return Run(model, hist, best[1], time.perf_counter() - start)


def fold_offset(model, offset):
    """Fold x -> x - offset into the exported first layer. Preserve the input ABI."""
    if type(offset) is not int or not 0 <= offset <= INPUT_SCALE:
        raise ValueError("input offset must be an integer in 0..16")
    layer = model.layers[0]
    if model.kind in DEPLOY:
        bias = tuple(b - offset * sum(row) for b, row in zip(layer.bias, layer.rows, strict=True))
    else:
        scale = offset / (INPUT_SCALE * layer.divisor)
        bias = tuple(
            float(F(b - scale * sum(row))) for b, row in zip(layer.bias, layer.rows, strict=True)
        )
    first = Layer(layer.rows, bias, layer.divisor)
    return Model(model.kind, model.width, (first, *model.layers[1:]))
