"""Independent int32 and float checks for each optional CUDA path, including k tails."""

import numpy as np

from codec import pack
from gpu import GPU, Arena
from inference import signed_nibbles
from spec import KIND, ROOT
from train import dump


def one(g, n, d, rows, mode, bits, decode, seed=311):
    rng = np.random.default_rng(seed)
    lim = {"INT8": 127, "INT4": 7, "T3": 1}[mode]
    w = rng.integers(-lim, lim + 1, (rows, d), dtype=np.int8)
    w[0, :] = 0
    ws = rng.uniform(0.001, 0.5, rows).astype(np.float32)
    a = np.frombuffer(pack(w, mode), np.uint8)
    if bits == 4:
        a = signed_nibbles(a)
    x = rng.standard_normal((n, d), dtype=np.float32)
    if n > 1:
        x[1] = 0
    x[0, 0] = np.float32(4.125)
    limit = (1 << (bits - 1)) - 1
    xs = np.maximum(np.abs(x).max(1) / np.float32(limit), np.float32(1e-12))
    q = np.rint(x / xs[:, None]).clip(-limit, limit).astype(np.int32)
    truth = q @ w.astype(np.int32).T
    expect = truth.astype(np.float32) * xs[:, None] * ws[None, :]
    pool = Arena(g)

    def device(k, v):
        return pool.buf(k, v.nbytes, 1)

    X = device("x", x)
    W = device("codes", a)
    S = device("row_gains", ws)
    Y = device("output", expect)
    XQ = pool.buf("q_x", n * d, 1)
    XG = pool.buf("x_gains", n)
    tmp = pool.buf("scratch", d * rows, 1)
    pool.open()
    try:
        X.put(x)
        W.put(a)
        S.put(ws)
        g.call("integer_linear", X, W, S, Y, XQ, XG, tmp, n, d, rows, KIND[mode], bits, int(decode))
        out = Y.get(expect.shape)
        gain = XG.get()
        np.testing.assert_allclose(gain, xs, rtol=1e-6, atol=1.0e-13)
        if bits == 8:
            computed = XQ.get((n, d), np.int8).astype(np.int32)
        else:
            raw = XQ.get(n * d // 2, np.uint8)
            both = np.stack([raw & 15, raw >> 4], axis=1).astype(np.int32).reshape(n, d)
            computed = np.where(both < 8, both, both - 16)
        np.testing.assert_array_equal(computed, q)
        np.testing.assert_allclose(out, expect, rtol=2.0e-6, atol=1.0e-5)
        # Repeat with unit gains so that INT32 accumulators can be checked exactly.
        S.put(np.ones(rows, np.float32))
        X.put(q.astype(np.float32))
        g.call("integer_linear", X, W, S, Y, XQ, XG, tmp, n, d, rows, KIND[mode], bits, int(decode))
        back = Y.get(expect.shape)
        # Nonzero rows contain at least one activation whose magnitude is the quantizer limit.
        np.testing.assert_array_equal(back, truth.astype(np.float32))
        return dict(
            n=n,
            d=d,
            rows=rows,
            mode=mode,
            bits=bits,
            decode=decode,
            absmax=float(np.abs(out - expect).max()),
            exact_accumulators=int(truth.size),
        )
    finally:
        pool.close()


def check():
    g = GPU("integer")
    result = []
    try:
        for d, rows in [
            (40, 120),
            (96, 96),
            (216, 864),
            (1024, 256),
            (1032, 96),
            (2048, 512),
            (2112, 128),
            (4096, 128),
            (8192, 64),
            (8448, 64),
        ]:
            for mode, bits in [("INT8", 8), ("INT4", 8), ("T3", 8), ("INT4", 4)]:
                result.append(one(g, 1, d, rows, mode, bits, True))
                result.append(one(g, 32, d, rows, mode, bits, False))
    finally:
        g.close()
    return result


if __name__ == "__main__":
    out = check()
    print(
        "cases",
        len(out),
        "exact dot products",
        sum(x["exact_accumulators"] for x in out),
        "max delta",
        max(x["absmax"] for x in out),
    )
    (ROOT / "checks").mkdir(exist_ok=True)
    dump(ROOT / "checks" / "integer.json", out)
