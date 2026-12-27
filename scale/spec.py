"""Data, flat parameter layout, on-disk sizes and paired experiment design."""

import hashlib
import math
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
T, V, H, L = 64, 65, 4, 3
KIND = {"FP32": 32, "FP16": 16, "INT8": 8, "INT4": 4, "T3": 3}
DISK = {"FP32": "FP32", "FP16": "FP16", "INT8": "W8", "INT4": "W4", "T3": "T3"}
MODES = tuple(KIND)
QUANT = MODES[2:]
HEADER = struct.Struct("<4s4s4sIII")
SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
PRIMARY_WIDTHS = (64, 96, 128, 192, 256, 384, 512, 768, 1024)
PRIMARY_CAPS = tuple((256 << 10) * 2**i for i in range(6))
EXT_WIDTHS = (1536, 2048)
EXT_CAPS = (16 << 20, 32 << 20)
WIDTHS = PRIMARY_WIDTHS + EXT_WIDTHS
CAPS = PRIMARY_CAPS + EXT_CAPS
SEEDS = (101, 102, 103, 104, 105, 106)
STEPS = 2400
BATCH = 16
INTERVAL = 200
GRADSCALE = 128.0
WORKSPACE = 4 << 20


def sha(a):
    return hashlib.sha256(a).hexdigest()


def corpus():
    buf = (ROOT / "data/tiny.txt").read_bytes()
    if sha(buf) != SHA:
        raise ValueError("corpus SHA256")
    left, right = int(0.8 * len(buf)), int(0.9 * len(buf))
    letters = bytes(sorted(set(buf[:left])))
    table = np.full(256, 255, dtype=np.uint8)
    table[np.frombuffer(letters, np.uint8)] = np.arange(len(letters))
    chars = table[np.frombuffer(buf, np.uint8)]
    if len(letters) != V or chars.max() >= V:
        raise ValueError("vocabulary")
    return chars[:left], chars[left:right], chars[right:], letters.decode("ascii")


def layout(d):
    if d < 8 or d > 4096 or d % 8:
        raise ValueError("d must be a positive multiple of 8 <=4096")
    s = {"pos": (T, d), "tok": (V, d)}
    for i in range(L):
        k = f"{i}."
        s.update(
            {
                k + "g1": (d,),
                k + "b1": (d,),
                k + "qkv": (3 * d, d),
                k + "proj": (d, d),
                k + "g2": (d,),
                k + "b2": (d,),
                k + "up": (4 * d, d),
                k + "down": (d, 4 * d),
            }
        )
    s["gn"] = (d,)
    s["bn"] = (d,)
    return s


def parts(d):
    loc = 0
    for name, shape in layout(d).items():
        yield name, shape, loc
        loc += math.prod(shape)
    assert loc == params(d)


def matrix(key):
    return "." in key and key.split(".")[1] in ("qkv", "proj", "up", "down")


def params(d):
    return 36 * d * d + 143 * d


def disk_bytes(d, mode):
    if mode in ("FP32", "FP16"):
        return HEADER.size + params(d) * (KIND[mode] // 8)
    nr = {"INT8": 1, "INT4": 2, "T3": 5}[mode]
    return HEADER.size + 4 * (143 + 27) * d + L * sum((i * d * d + nr - 1) // nr for i in [3, 1, 4, 4])


def fit_width(cap, mode):
    lo = 0
    while disk_bytes(lo + 8, mode) <= cap:
        lo += 8
    if not lo or lo > 4096:
        raise ValueError("unsupported budget")
    return lo


def configurations():
    cases = {(d, m) for d in WIDTHS for m in MODES}
    cases.update((fit_width(c, m), m) for c in CAPS for m in MODES)
    return sorted(cases, key=lambda x: (x[0], MODES.index(x[1])))


def initial(d, seed):
    # Scaled initial logits and residual projections across widths.
    rng = np.random.default_rng(seed)
    for key, shape, off in parts(d):
        if len(shape) == 1:
            a = np.full(shape, float(key.split(".")[-1].startswith("g")), np.float32)
        else:
            a = rng.standard_normal(shape, dtype=np.float32)
            std = 0.02 * math.sqrt(96 / d)
            if key.split(".")[-1] in ("proj", "down"):
                std /= math.sqrt(6)
            a *= np.float32(std)
        yield key, a, off


def samples(seed, nchars, steps, batch):
    return np.random.default_rng(87000 + seed).integers(
        0, nchars - T, size=(steps, batch), dtype=np.int32
    )


def peak_lr(d):
    return 0.0015 * min(1.0, math.sqrt(192 / d))


def schedule(d, steps, lr_mul=1.0):
    warm = min(100, max(1, steps // 5))

    def lr(i):
        p = i / warm if i <= warm else 0.1 + 0.45 * (1 + math.cos(math.pi * (i - warm) / (steps - warm)))
        return lr_mul * peak_lr(d) * p

    return np.array(
        [(lr(i), 1 / (1 - 0.9**i), 1 / math.sqrt(1 - 0.95**i), 0.05) for i in range(1, steps + 1)],
        dtype=np.float32,
    )


def targets(seq):
    return (len(seq) - 1) // T * T
