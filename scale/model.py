"""Three-block causal Transformer. Each graph replays the same operator order."""

import hashlib
import math

import numpy as np

from gpu import Arena
from spec import (
    BATCH,
    GRADSCALE,
    KIND,
    QUANT,
    STEPS,
    H,
    L,
    T,
    V,
    corpus,
    initial,
    matrix,
    params,
    parts,
    samples,
    schedule,
    sha,
    targets,
)


def metrics(raw, loss, pred):
    y = raw[1 : len(loss) + 1]
    if not np.isfinite(loss).all() or loss.min() < 0 or pred.min() < 0 or pred.max() >= V:
        raise FloatingPointError("invalid evaluation")
    nll = loss.mean(dtype=np.float64)
    return dict(
        n=len(loss),
        nll=float(nll),
        bpc=float(nll / math.log(2)),
        ppl=math.exp(nll),
        acc=float((pred == y).mean()),
    )


class Scoring:
    def setup_eval(self, max_tokens):
        n = self.n
        self.capacity = math.ceil(max_tokens / n) * n
        a = self.arena.buf
        self.input = a("input", n, 1)
        self.target = a("target", n, 1)
        self.loss = a("loss", n)
        self.pred = a("pred", n)
        self.evaldata = a("eval_raw", self.capacity + 1, 1)
        self.evstep = a("eval_step", 1)
        self.evresult = a("eval_loss", self.capacity)
        self.evpred = a("eval_predictions", self.capacity)

    def evalgraph(self):
        op = self.gpu.call
        op("eval_get", self.evaldata, self.evstep, self.input, self.target, self.n)
        self.forward(False)
        op("xent", self.logits, self.target, self.loss, self.pred, None, self.n, 1.0)
        op("eval_store", self.loss, self.pred, self.evstep, self.evresult, self.evpred, self.n)

    def evaluate(self, seq, full=False):
        n = targets(seq)
        if n < 1 or n > self.capacity or seq.max() >= V:
            raise ValueError("bad evaluation data")
        op = self.gpu.call
        op("select_graph", 1)
        self.evaldata.put(seq[: n + 1])
        self.evstep.wipe()
        self.prepare(False)
        if not getattr(self, "eval_captured", False):
            self.evalgraph()
            op("syncgpu")
            self.gpu.capture(self.evalgraph)
            self.evstep.wipe()
            self.eval_captured = True
        op("repeat", math.ceil(n / self.n))
        loss = self.evresult.get(n)
        pred = self.evpred.get(n, np.int32)
        op("select_graph", 0)
        scores = metrics(seq, loss, pred)
        return (scores, loss, pred) if full else scores


class Trainer(Scoring):
    def __init__(self, gpu, d, mode, seed=101, steps=STEPS, batch=BATCH, lr_mul=1.0, data=None):
        self.gpu = gpu
        self.d = d
        self.mode = mode
        self.mixed = int(mode != "FP32")
        self.kind = KIND[mode]
        self.batch = batch
        self.n = n = T * batch
        self.seed = seed
        self.lr_mul = lr_mul
        self.steps = steps
        self.p = p = params(d)
        self.train, self.valid, self.test, self.vocab = data or corpus()
        self.arena = Arena(gpu)
        a = self.arena.buf
        s = n * d
        self.w = a("master", p)
        self.dw = a("gradient", p)
        self.m = a("adam_m", p)
        self.v = a("adam_v", p)
        self.master = {}
        self.grad = {}
        self.live = {}
        self.infervec = {}
        for key, shape, off in parts(d):
            elements = math.prod(shape)
            w = self.w.at(4 * off, 4 * elements)
            self.master[key] = w
            self.grad[key] = self.dw.at(4 * off, 4 * elements)
            if self.mixed and (matrix(key) or key == "tok"):
                self.live[key] = a("cast_" + key, elements, 2)
            else:
                self.live[key] = w
            if mode == "FP16" and not matrix(key):
                self.infervec[key] = a("rounded_" + key, elements)
            elif not matrix(key):
                self.infervec[key] = w
        self.x = [a("res" + str(i), s) for i in range(2 * L + 1)]
        self.qkv = [a("qkv" + str(i), 3 * s) for i in range(L)]
        self.prob = [a("prob" + str(i), n * T * H) for i in range(L)]
        self.mix = [a("att" + str(i), s) for i in range(L)]
        self.pre = [a("fc" + str(i), 4 * s) for i in range(L)]
        self.a = a("tmp_a", 4 * s)
        self.b = a("tmp_b", 4 * s)
        self.c = a("tmp_c", 4 * s)
        self.tmp = a("tmp_att", s)
        self.da = a("grad_att", n * T * H)
        self.dx = a("delta", s)
        self.stats = a("stats", n * 2)
        self.hx = a("fp16_x", s * 4, 2) if self.mixed else None
        self.hy = a("fp16_y", max(s * 4, n * V), 2) if self.mixed else None
        self.logits = a("logits", n * V)
        self.dz = a("dlogits", n * V)
        self.setup_eval(max(targets(self.valid), targets(self.test)))
        self.raw = a("corpus", len(self.train), 1)
        self.order = a("order", steps * batch)
        self.cfg = a("schedule", steps * 4)
        self.step = a("step", 1)
        self.log = a("history", steps * 2)
        self.sums = a("sums", 2048)
        self.scale = a("clip", 1)

    def start(self):
        self.arena.open()
        init = hashlib.sha256()
        for key, value, _ in initial(self.d, self.seed):
            self.master[key].put(value)
            init.update(value)
        ix = samples(self.seed, len(self.train), self.steps, self.batch)
        cfg = schedule(self.d, self.steps, self.lr_mul)
        self.raw.put(self.train)
        self.order.put(ix)
        self.cfg.put(cfg)
        self.ids = dict(
            init=init.hexdigest(), order=sha(ix), cfg=sha(cfg), training_data=sha(self.train)
        )
        return self

    def prepare(self, training):
        op = self.gpu.call
        self.vec = self.master if training else self.infervec
        if not self.mixed:
            return
        for key, shape, _off in parts(self.d):
            w = self.master[key]
            if self.mode == "FP16" and not training and not matrix(key):
                op("convert", w, self.infervec[key], math.prod(shape), 0)
            if matrix(key) and self.mode in QUANT:
                op("quant", w, self.live[key], None, None, *shape, self.kind)
            elif matrix(key) or key == "tok":
                op("convert", w, self.live[key], math.prod(shape), 16)

    def ln(self, key, x):
        self.gpu.call(
            "norm", x, self.vec[key], self.vec[key.replace("g", "b")], self.a, self.stats, self.n, self.d
        )

    def linear(self, key, x, y, i, o):
        self.gpu.call("forward_mm", x, self.live[key], y, self.hx, self.n, i, o, self.mixed)

    def backlinear(self, key, x, dy, dx, i, o):
        self.gpu.call(
            "backward_mm",
            x,
            self.live[key],
            dy,
            dx,
            self.grad[key],
            self.hx,
            self.hy,
            self.n,
            i,
            o,
            self.mixed,
        )

    def backln(self, key, x, dy, add=1):
        self.gpu.call(
            "norm_back",
            x,
            self.master[key],
            dy,
            self.stats,
            self.dx,
            self.grad[key],
            self.grad[key.replace("g", "b")],
            self.n,
            self.d,
            add,
        )

    def dropkey(self, i):
        return (self.seed * 1031 + i * 1000003) & 0x7FFFFFFF

    def forward(self, training):
        n, d = self.n, self.d
        s = n * d
        op = self.gpu.call
        step = self.step if training else None
        op("embed", self.input, self.vec["tok"], self.vec["pos"], self.x[0], n, d)
        for i in range(L):
            key = f"{i}."
            x, y, z = self.x[i * 2 : i * 2 + 3]
            self.ln(key + "g1", x)
            self.linear(key + "qkv", self.a, self.b, d, 3 * d)
            op("attention", self.b, self.qkv[i], self.prob[i], self.mix[i], self.c, n, d)
            self.linear(key + "proj", self.mix[i], self.b, d, d)
            op("residual", x, self.b, y, s, step, self.dropkey(i * 2))
            self.ln(key + "g2", y)
            self.linear(key + "up", self.a, self.pre[i], d, 4 * d)
            op("gelu", self.pre[i], self.b, 4 * s, None)
            self.linear(key + "down", self.b, self.c, 4 * d, d)
            op("residual", y, self.c, z, s, step, self.dropkey(i * 2 + 1))
        self.ln("gn", self.x[-1])
        self.linear("tok", self.a, self.logits, d, V)

    def backward(self):
        op = self.gpu.call
        n, d = self.n, self.d
        s = n * d
        self.backlinear("tok", self.a, self.dz, self.b, d, V)
        self.backln("gn", self.x[-1], self.b, 0)
        for i in reversed(range(L)):
            key = f"{i}."
            x, y = self.x[2 * i : 2 * i + 2]
            op("residual", None, self.dx, self.c, s, self.step, self.dropkey(i * 2 + 1))
            op("gelu", self.pre[i], self.a, 4 * s, None)
            self.backlinear(key + "down", self.a, self.c, self.b, 4 * d, d)
            op("gelu", self.pre[i], self.c, 4 * s, self.b)
            self.ln(key + "g2", y)
            self.backlinear(key + "up", self.a, self.c, self.b, d, 4 * d)
            self.backln(key + "g2", y, self.b)
            op("residual", None, self.dx, self.c, s, self.step, self.dropkey(i * 2))
            self.backlinear(key + "proj", self.mix[i], self.c, self.b, d, d)
            op(
                "attention_back",
                self.b,
                self.qkv[i],
                self.prob[i],
                self.c,
                self.a,
                self.da,
                self.tmp,
                n,
                d,
            )
            self.ln(key + "g1", x)
            self.backlinear(key + "qkv", self.a, self.c, self.b, d, 3 * d)
            self.backln(key + "g1", x, self.b)
        op("embed_back", self.input, self.dx, self.grad["tok"], self.grad["pos"], n, d)

    def training_op(self, update=True):
        op = self.gpu.call
        op("gather", self.raw, self.order, self.step, self.input, self.target, self.n)
        self.prepare(True)
        self.forward(True)
        op("xent", self.logits, self.target, self.loss, None, self.dz, self.n, GRADSCALE / self.n)
        self.backward()
        if update:
            self.optimize()

    def optimize(self):
        self.gpu.call(
            "optimize",
            self.w,
            self.dw,
            self.m,
            self.v,
            self.p,
            self.d,
            self.sums,
            self.scale,
            self.cfg,
            self.step,
            self.loss,
            self.log,
            self.n,
            1 / GRADSCALE,
        )

    def close(self):
        self.arena.close()
