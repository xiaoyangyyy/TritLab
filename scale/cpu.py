"""Portable NumPy decoder for the actual files. No CUDA, network or Torch required."""

import argparse
import math
from pathlib import Path

import numpy as np

from codec import dense, fields, parse, unpack
from spec import H, L, T, V, corpus, matrix, targets


def ln(x, g, b):
    a = x - x.mean(-1, keepdims=True)
    return a * (1 / np.sqrt((a * a).mean(-1, keepdims=True) + np.float32(1.0e-5))) * g + b


def softmax(x):
    a = np.exp(x - x.max(-1, keepdims=True))
    return a / a.sum(-1, keepdims=True)


def cdf(x):
    # Abramowitz and Stegun 7.1.26, implemented here using only NumPy.
    a = np.abs(x) * np.float32(1 / math.sqrt(2))
    t = 1 / (1 + np.float32(0.3275911) * a)
    p = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    return 0.5 * (1 + np.copysign(1 - p * np.exp(-a * a), x))


def half(x):
    return x.astype(np.float16).astype(np.float32)


class Decoder:
    def __init__(self, path, stream=False):
        if isinstance(path, Path):
            blob = np.memmap(path, dtype=np.uint8, mode="r") if stream else path.read_bytes()
        else:
            blob = path
        self.d, self.mode, _ = parse(blob, True)
        self.mixed = self.mode != "FP32"
        self.w = {}
        self.layers = {}
        self.deferred = {}

        def non_projection():
            for k, shape, data, scale in fields(blob, True):
                if matrix(k):
                    self.deferred[k] = (shape, data, scale)
                else:
                    yield k, data.reshape(shape).astype(np.float32)

        for k, w in non_projection() if stream else dense(blob, True):
            if len(w.shape) == 2 and k != "pos":
                self.layers[k] = half(w) if self.mixed else w
            if k in {"tok", "pos"} or len(w.shape) == 1:
                self.w[k] = w
        self.letters = corpus()[-1]

    def mm(self, x, key):
        if key in self.deferred:
            shape, data, scale = self.deferred[key]
            if scale is None:
                w = data.reshape(shape).astype(np.float32, copy=False)
            else:
                w = unpack(data, math.prod(shape), self.mode).reshape(shape) * scale[:, None]
                w = half(w)
            return (half(x) if self.mixed else x) @ w.T
        return (half(x) if self.mixed else x) @ self.layers[key].T

    def norm(self, x, key):
        return ln(x, self.w[key], self.w[key.replace("g", "b")])

    def forward(self, ids):
        b, t = ids.shape
        if not (1 <= t <= T and ids.max() < V and ids.min() >= 0):
            raise ValueError("input")
        d = self.d
        x = self.w["tok"][ids] + self.w["pos"][:t]
        for i in range(L):
            k = f"{i}."
            y = self.mm(self.norm(x, k + "g1"), k + "qkv")
            q, key, v = y.reshape(b, t, 3, H, d // H).transpose(2, 0, 3, 1, 4)
            scores = (q @ key.swapaxes(-2, -1)) * np.float32(1 / math.sqrt(d // H))
            scores[:, :, np.triu_indices(t, 1)[0], np.triu_indices(t, 1)[1]] = -np.inf
            z = (softmax(scores) @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
            x = x + self.mm(z, k + "proj")
            u = self.mm(self.norm(x, k + "g2"), k + "up")
            x = x + self.mm(u * cdf(u), k + "down")
        return self.mm(self.norm(x, "gn"), "tok")

    def sample(self, text, n, seed=101, temp=0.8):
        if not text or n < 0 or temp < 0:
            raise ValueError("invalid prompt, length or temperature")
        ids = [self.letters.index(a) for a in text]
        rng = np.random.default_rng(seed)
        for _ in range(n):
            z = self.forward(np.array([ids[-T:]]))[0, -1].astype(np.float64)
            pick = z.argmax() if temp == 0 else rng.choice(V, p=softmax(z / temp))
            text += self.letters[pick]
            ids.append(pick)
        return text

    def evaluate(self, s, batch=16, limit=0):
        n = targets(s)
        if limit:
            n = min(n, limit * T)
        a = s[:n].reshape(-1, T)
        b = s[1 : n + 1].reshape(-1, T)
        tot = acc = 0
        for i in range(0, len(a), batch):
            y = b[i : i + batch].ravel()
            z = self.forward(a[i : i + batch]).reshape(-1, V).astype(np.float64)
            prob = softmax(z)
            tot -= float(np.log(prob[np.arange(len(y)), y]).sum())
            acc += int((prob.argmax(1) == y).sum())
        return dict(n=n, nll=tot / n, ppl=math.exp(tot / n), bpc=tot / n / math.log(2), acc=acc / n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--prompt", default="KING RICHARD:\n")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--test", action="store_true")
    p.add_argument("--blocks", type=int, default=0)
    p.add_argument(
        "--stream", action="store_true", help="memory-map and unpack one projection at a time"
    )
    a = p.parse_args()
    dec = Decoder(a.file, stream=a.stream)
    if a.test:
        print(dec.evaluate(corpus()[2], limit=a.blocks))
    else:
        print(dec.sample(a.prompt, a.length, a.seed, a.temperature))
