"""On-device deployment of a checked TDL1 stream. Batch prefill and true incremental KV decode."""

import math
import statistics

import numpy as np

from codec import fields, parse
from gpu import Arena
from model import Scoring
from spec import BATCH, KIND, QUANT, WORKSPACE, H, L, T, V


class Inference(Scoring):
    def __init__(self, gpu, blob, task, batch=BATCH, max_tokens=0, variant="main"):
        if task not in {"score", "prefill", "decode"}:
            raise ValueError(task)
        self.gpu = gpu
        self.task = task
        self.decode = task == "decode"
        self.score = task == "score"
        self.d, self.mode, self.size = parse(blob, slot=True)
        self.kind = KIND[self.mode]
        self.mixed = int(self.kind != 32)
        self.variant = variant
        if variant not in ("main", "A8", "A4", "BLAS"):
            raise ValueError(variant)
        self.integer = variant in ("A8", "A4")
        if self.integer and (self.mode not in QUANT or variant == "A4" and self.mode != "INT4"):
            raise ValueError("unsupported integer control")
        if self.integer and gpu.library != "integer":
            raise ValueError("use the optional integer library")
        if variant == "BLAS" and self.mode in QUANT:
            raise ValueError("BLAS control is for FP baselines")
        self.n = n = 1 if self.decode else batch * T
        d = self.d
        s = n * d
        self.arena = Arena(gpu, 0 if self.decode and variant != "BLAS" else WORKSPACE)
        a = self.arena.buf
        self.w = {}
        self.sc = {}
        self.resident = 0
        for name, shape, data, scale in fields(blob, slot=True):
            # LayerNorm stays FP32. FP16 token and position tables stay half.
            unit = 4 if len(shape) == 1 else data.itemsize
            self.w[name] = a("w_" + name, data.size, unit)
            self.resident += data.size * unit
            if scale is not None:
                self.sc[name] = a("s_" + name, len(scale))
                self.resident += scale.nbytes
        if self.integer:
            self.xscale = a("activation_scales", n)
            self.hx = a("activation_codes", s * 4, 1)
            self.expanded = None
            if not self.decode:
                room = 4 * d * d if self.variant == "A8" and self.kind != 8 else 0
                self.expanded = a("expanded_one_layer", max(room, 2 * V * d), 1)
        elif not self.decode and self.mode in QUANT:
            self.expanded = a("expanded_one_layer", max(4 * d * d, V * d), 2)
        if not self.integer:
            if (not self.decode or variant == "BLAS") and self.mixed:
                self.hx = a("cast_activation", s * 4, 2)
            else:
                self.hx = None
        self.x = a("residual", s)
        self.a = a("normalized", s)
        self.b = a("projected", 4 * s)
        self.c = a("intermediate", 4 * s)
        self.logits = a("logits", n * V)
        if self.decode:
            self.kv = [a("kv" + str(i), 2 * T * d) for i in range(L)]
            self.pos = a("cursor", 1)
            self.input = a("stream", T, 1)
            self.out = a("output", T * V)
        else:
            self.qkv = a("attention_qkv", 3 * s)
            self.prob = a("attention_probs", n * T * H)
            if self.score:
                self.setup_eval(max_tokens)
            else:
                self.input = a("stream", n, 1)
        self.arena.open()
        for key, shape, data, scale in fields(blob, slot=True):
            if self.variant == "A4" and scale is not None:
                data = signed_nibbles(data)
            self.w[key].put(data.astype(np.float32) if len(shape) == 1 else data)
            if scale is not None:
                self.sc[key].put(scale)
        self.ready = False

    def close(self):
        self.arena.close()

    def prepare(self, training):
        pass

    def ln(self, key):
        self.gpu.call(
            "norm", self.x, self.w[key], self.w[key.replace("g", "b")], self.a, None, self.n, self.d
        )

    def linear(self, key, x, y, i, o):
        op = self.gpu.call
        w, sc = self.w[key], self.sc.get(key)
        if self.integer and sc is not None:
            op(
                "integer_linear",
                x,
                w,
                sc,
                y,
                self.hx,
                self.xscale,
                self.expanded,
                self.n,
                i,
                o,
                self.kind,
                int(self.variant[1]),
                int(self.decode),
            )
        elif self.decode and self.variant != "BLAS":
            mode = 17 if key == "tok" and self.mode in QUANT else self.kind
            op("packed_mv", x, w, sc, y, o, i, mode)
        else:
            if self.mode in QUANT:
                if sc is not None:
                    op("expand", w, sc, self.expanded, o, i, self.kind)
                else:
                    op("convert", w, self.expanded, i * o, 16)
                w = self.expanded
            op("forward_mm", x, w, y, self.hx, self.n, i, o, self.mixed)

    def forward(self, training=False):
        op = self.gpu.call
        n, d = self.n, self.d
        s = n * d
        if self.decode:
            op(
                "token_step",
                self.input,
                self.pos,
                self.w["tok"],
                self.w["pos"],
                self.x,
                d,
                int(self.kind == 16),
            )
        else:
            op(
                "embed16" if self.kind == 16 else "embed",
                self.input,
                self.w["tok"],
                self.w["pos"],
                self.x,
                n,
                d,
            )
        for i in range(L):
            key = f"{i}."
            self.ln(key + "g1")
            self.linear(key + "qkv", self.a, self.b, d, 3 * d)
            if self.decode:
                op("kv_step", self.b, self.kv[i], self.pos, self.a, d)
            else:
                op("attention", self.b, self.qkv, self.prob, self.a, self.c, n, d)
            self.linear(key + "proj", self.a, self.b, d, d)
            op("residual", self.x, self.b, self.x, s, None, 0)
            self.ln(key + "g2")
            self.linear(key + "up", self.a, self.b, d, 4 * d)
            op("gelu", self.b, self.c, 4 * s, None)
            self.linear(key + "down", self.c, self.b, 4 * d, d)
            op("residual", self.x, self.b, self.x, s, None, 0)
        self.ln("gn")
        self.linear("tok", self.a, self.logits, d, V)
        if self.decode:
            op("store_step", self.logits, self.out, self.pos)

    def setup(self, seq):
        if self.score:
            raise ValueError("use evaluate")
        k = T if self.decode else self.n
        if len(seq) < k or seq[:k].max() >= V or seq.dtype != np.uint8:
            raise ValueError("bad token sequence")
        self.input.put(seq[:k])
        self.gpu.call("select_graph", 0)
        if self.decode:
            self.pos.wipe()
        if not self.ready:
            self.forward()
            self.gpu.call("syncgpu")
            self.gpu.capture(self.forward)
            self.ready = True
            if self.decode:
                self.pos.wipe()

    def output(self, seq):
        self.setup(seq)
        self.gpu.call("repeat", T if self.decode else 1)
        return self.out.get((T, V)) if self.decode else self.logits.get((self.n, V))

    def speed(self, seq, groups=7, target_ms=35):
        self.setup(seq)
        warm = T if self.decode else 3
        self.gpu.timed(warm)
        ms, _ = self.gpu.timed(warm)
        loops = max(1, min(96, math.ceil(target_ms / max(0.001, ms))))
        count = loops * warm
        pairs = [self.gpu.timed(count) for _ in range(groups)]
        samples = [a for a, b in pairs]
        wall = [b for a, b in pairs]
        if min(samples + wall) <= 0:
            raise ValueError("invalid event time")
        tokens = count * self.n
        return dict(
            arena=self.arena.size,
            resident=self.resident,
            workspace=self.arena.workspace,
            cuda_delta=self.arena.free - self.arena.after,
            batch=1 if self.decode else self.n // T,
            tokens_per_repeat=tokens,
            ms=samples,
            wall_ms=wall,
            tok_s=1000 * tokens / statistics.median(samples),
            wall_tok_s=1000 * tokens / statistics.median(wall),
            us_per_token=1000 * statistics.median(samples) / tokens,
        )


def signed_nibbles(code):
    """One-time offset-7 to two's-complement repack, retaining two codes per byte."""
    lo = ((code & 15).astype(np.int16) - 7) & 15
    hi = ((code >> 4).astype(np.int16) - 7) & 15
    return (lo | (hi << 4)).astype(np.uint8)


def compare_kv(full, incremental):
    a = full[:T].astype(np.float64)
    b = incremental.astype(np.float64)

    def soft(x):
        u = np.exp(x - x.max(axis=-1, keepdims=True))
        return u / u.sum(axis=-1, keepdims=True)

    stats = dict(
        max_logit=float(np.max(np.abs(a - b))),
        mean_logit=float(np.mean(np.abs(a - b))),
        mean_tv=float(0.5 * np.abs(soft(a) - soft(b)).sum(axis=-1).mean()),
        agree=float((a.argmax(1) == b.argmax(1)).mean()),
    )
    if not np.isfinite(list(stats.values())).all() or stats["mean_tv"] > 0.01:
        raise AssertionError(stats)
    return stats


def benchmark(gpu, blob, seq, batch=BATCH, groups=7, target_ms=35, decode_first=False, variant="main"):
    ans = {}
    z = {}
    for key in ("decode", "prefill") if decode_first else ("prefill", "decode"):
        obj = Inference(gpu, blob, key, batch, variant=variant)
        try:
            z[key] = obj.output(seq)[:T].copy()
            ans[key] = obj.speed(seq, groups, target_ms)
        finally:
            obj.close()
    ans["kv_check"] = compare_kv(z["prefill"], z["decode"])
    return ans


def score(gpu, blob, seqs, batch=BATCH, variant="main"):
    obj = Inference(gpu, blob, "score", batch, max(len(s) for s in seqs.values()), variant=variant)
    try:
        return {name: obj.evaluate(seq, full=True) for name, seq in seqs.items()}
    finally:
        obj.close()
