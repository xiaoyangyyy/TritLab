"""Unlabelled latent prototype discovery, plus a separate stream of outcome evidence.

The induction API has no class or action argument. IDs refer to geometric
regions in an encoder, not to known semantic names.
"""

import hashlib
import re
from dataclasses import dataclass

import numpy as np

from tritlab.network import compile_model
from tritlab.train import Kernel

from .knowledge import Knowledge
from .protocol import CAP

SCALE = 1024
MIN_GROUP = 5
RADIUS = 0.82


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("expected a finite matrix")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def hidden(model, x):
    return Kernel(model)(x, True)[-2]


def model_id(model):
    return hashlib.sha256(model.dumps()).hexdigest()


def assign(x, w):
    """Return winner and cosine-like score against fixed point directions."""
    if not len(w):
        raise ValueError("empty dictionary")
    # Keep integer dot products exact *before* normalization. Scaling each
    # coordinate first can turn an exact tie into a platform-dependent winner.
    a = np.asarray(x)
    unit = normalize(a)
    directions = np.asarray(w, dtype=float)
    if np.issubdtype(a.dtype, np.integer) and np.max(np.abs(a.astype(float)), initial=0) <= 16:
        dots = a.astype(np.int64) @ directions.astype(np.int64).T
        winner = dots.argmax(1)
        length = np.maximum(np.linalg.norm(a.astype(float), axis=1), 1e-12)
        return winner, dots[np.arange(len(a)), winner] / (SCALE * length)
    z = unit @ directions.T / SCALE
    winner = z.argmax(1)
    return winner, z[np.arange(len(z)), winner]


def directions(x, limit, *, radius=RADIUS, fixed=False):
    """Novelty driven seeds, spherical Lloyd refinement and support pruning."""
    x = normalize(x)
    x = x[np.linalg.norm(x, axis=1) > 0.5]
    if len(x) < MIN_GROUP or limit <= 0:
        return np.empty((0, x.shape[1]))
    centers = [x[0]]
    best = x @ x[0]
    for _ in range(1, limit):
        j = int(np.argmin(best))
        if best[j] >= (0.999999999 if fixed else radius):
            break
        centers.append(x[j])
        best = np.maximum(best, x @ x[j])
    c = np.stack(centers)
    for _ in range(12):
        lab = (x @ c.T).argmax(1)
        counts = np.bincount(lab, minlength=len(c))
        total = np.zeros_like(c)
        np.add.at(total, lab, x)
        valid = (counts > 0) & (np.linalg.norm(total, axis=1) > 1e-10)
        if not valid.any():
            break
        new = normalize(total[valid])
        if len(new) == len(c) and np.max(abs(c - new)) < 1e-9:
            c = new
            break
        c = new
    # Small clusters may be outliers. The equal-capacity control keeps them.
    if not fixed:
        n = np.bincount((x @ c.T).argmax(1), minlength=len(c))
        c = c[n >= MIN_GROUP]
    return c


def symbol(i):
    if type(i) is not int or i < 0:
        raise ValueError("nonnegative symbol id expected")
    return f"S{i + 1:03}"


@dataclass(frozen=True)
class Dictionary:
    encoder: str
    vectors: tuple
    cuts: tuple
    counts: tuple
    examples: tuple
    first: int

    def __post_init__(self):
        n = len(self.vectors)
        if (
            not isinstance(self.encoder, str)
            or not re.fullmatch(r"[0-9a-f]{64}", self.encoder)
            or not 1 <= n <= 256
            or type(self.first) is not int
            or not 1 <= self.first <= n
            or any(len(a) != n for a in (self.cuts, self.counts, self.examples))
        ):
            raise ValueError("inconsistent dictionary")
        dim = len(self.vectors[0])
        for row in self.vectors:
            if (
                not 1 <= dim <= 512
                or len(row) != dim
                or not any(row)
                or any(type(v) is not int or abs(v) > SCALE for v in row)
            ):
                raise ValueError("invalid direction")
        if any(type(v) is not int or not 1 <= v <= SCALE for v in self.cuts):
            raise ValueError("invalid membership cut")
        if any(type(v) is not int or v < 0 for v in self.counts):
            raise ValueError("invalid count")
        if any(
            len(row) > min(n, 3)
            or any(type(v) is not int or not 0 <= v < sum(self.counts) for v in row)
            for row, n in zip(self.examples, self.counts, strict=True)
        ):
            raise ValueError("invalid exemplar index")

    def to_dict(self):
        return dict(
            format="TLSD5",
            encoder=self.encoder,
            vectors=self.vectors,
            cuts=self.cuts,
            counts=self.counts,
            examples=self.examples,
            first=self.first,
        )

    @classmethod
    def from_dict(cls, r):
        if (
            not isinstance(r, dict)
            or set(r) != {"format", "encoder", "vectors", "cuts", "counts", "examples", "first"}
            or r["format"] != "TLSD5"
        ):
            raise ValueError("expected TLSD5")
        try:
            return cls(
                r["encoder"],
                tuple(map(tuple, r["vectors"])),
                tuple(r["cuts"]),
                tuple(r["counts"]),
                tuple(map(tuple, r["examples"])),
                r["first"],
            )
        except TypeError as e:
            raise ValueError("invalid TLSD5 arrays") from e

    def recognize(self, x):
        x = np.asarray(x)
        idx, sim = assign(x, self.vectors)
        cut = np.asarray(self.cuts)[idx]
        if np.issubdtype(x.dtype, np.integer) and np.max(np.abs(x.astype(float)), initial=0) <= 16:
            # Same integer predicate as the exported TASM path, including equality.
            x = x.astype(np.int64)
            dot = (x * np.asarray(self.vectors, dtype=np.int64)[idx]).sum(1)
            valid = (dot > 0) & (dot**2 >= (x * x).sum(1) * cut**2)
        else:
            valid = sim * SCALE >= cut
        return idx, sim, valid

    def encode(self, model, x):
        if model_id(model) != self.encoder:
            raise ValueError("dictionary is bound to another encoder")
        return self.recognize(hidden(model, x))


def make_dictionary(x, w, encoder, first):
    if not len(w):
        raise ValueError("not enough stable directions")
    idx, sim = assign(x, w)
    counts = np.bincount(idx, minlength=len(w))
    # Lower 5% training similarity per symbol, shrunk toward global value.
    base = np.quantile(sim, 0.05)
    cuts = []
    examples = []
    for j, n in enumerate(counts):
        rows = np.flatnonzero(idx == j)
        low = np.quantile(sim[rows], 0.05) if n else base
        cut = (n * low + 10 * base) / (n + 10)
        cuts.append(min(SCALE, max(1, round(float(cut) * SCALE))))
        examples.append(tuple(int(k) for k in rows[np.argsort(-sim[rows], kind="stable")[:3]]))
    return Dictionary(
        encoder,
        tuple(map(tuple, np.asarray(w, dtype=int).tolist())),
        tuple(cuts),
        tuple(counts.tolist()),
        tuple(examples),
        first,
    )


def discover(x, encoder, cap=24, *, fixed=False):
    """Start a dictionary using unlabelled hidden activation vectors only."""
    if type(cap) is not int or not 1 <= cap <= 256:
        raise ValueError("invalid capacity")
    w = np.rint(directions(x, cap, fixed=fixed) * SCALE).astype(np.int64)
    return make_dictionary(x, w, encoder, len(w))


def expand(old, history, stream, cap=CAP):
    """Freeze IDs/directions. Only refit coverage cutoffs on all unlabelled inputs."""
    if type(cap) is not int or not len(old.vectors) <= cap <= 256:
        raise ValueError("invalid capacity")
    if len(history) != sum(old.counts):
        raise ValueError("history size does not match dictionary")
    old_idx, sim, valid = old.recognize(stream)
    # A new symbol can only be seeded by a rejected sample.
    extra = directions(np.asarray(stream)[~valid], cap - len(old.vectors))
    if len(extra):
        extra = extra[np.max(extra @ normalize(old.vectors).T, axis=1) < 0.98]
    w = np.vstack((old.vectors, np.rint(extra * SCALE).astype(int)))
    return make_dictionary(np.vstack((history, stream)), w, old.encoder, old.first)


class Feedback:
    """Independent evidence counts per symbol, uniform Beta(1,1) prior."""

    def __init__(self, n):
        if type(n) is not int or not 1 <= n <= 256:
            raise ValueError("invalid number of symbols")
        self.good = np.zeros(n, dtype=np.int64)
        self.bad = np.zeros(n, dtype=np.int64)

    def update(self, idx, labels):
        i = np.asarray(idx)
        y = np.asarray(labels)
        if (
            i.ndim != 1
            or i.shape != y.shape
            or not np.issubdtype(i.dtype, np.integer)
            or np.any(i < 0)
            or np.any(i >= len(self.good))
            or not np.issubdtype(y.dtype, np.signedinteger)
            or np.any((y != 1) & (y != -1))
        ):
            raise ValueError("expected valid symbol indices and ±1 feedback")
        np.add.at(self.good, i, y == 1)
        np.add.at(self.bad, i, y == -1)
        return self

    @property
    def margin(self):
        return (self.good - self.bad) / (self.good + self.bad + 2.0)

    def states(self):
        # Posterior correctness must exceed 2/3; equality abstains.
        delta = self.good - self.bad
        return np.where(3 * np.abs(delta) > self.good + self.bad + 2, np.sign(delta), 0).astype(int)

    def to_dict(self):
        return dict(good=self.good.tolist(), bad=self.bad.tolist())

    @classmethod
    def from_dict(cls, r):
        if (
            not isinstance(r, dict)
            or set(r) != {"good", "bad"}
            or not all(isinstance(x, list) for x in r.values())
            or len(r["good"]) != len(r["bad"])
        ):
            raise ValueError("invalid feedback document")
        obj = cls(len(r["good"]))
        for k in ("good", "bad"):
            if any(type(x) is not int or not 0 <= x < 1_000_000_000 for x in r[k]):
                raise ValueError("invalid evidence count")
            getattr(obj, k)[:] = r[k]
        return obj

    def rules(self):
        ids = [symbol(i) for i in range(len(self.good))]
        rules = [
            dict(id="learn_" + ids[j], head="route", expr=ids[j], then=int(v))
            for j, v in enumerate(self.states())
            if v
        ]
        # Empty knowledge still exposes an explicitly unknown goal.
        if not rules:
            return Knowledge(
                [*ids, "route", "enabled"],
                [dict(id="gate", head="action", expr={"all": ["route", "enabled"]})],
                "action",
            )
        return Knowledge(
            [*ids, "enabled"],
            [*rules, dict(id="gate", head="action", expr={"all": ["route", "enabled"]})],
            "action",
        )


def grounded(dictionary, feedback, model, pixels, enabled=1):
    if len(feedback.good) != len(dictionary.vectors):
        raise ValueError("feedback/dictionary mismatch")
    idx, sim, ok = dictionary.encode(model, [pixels])
    i = int(idx[0])
    kb = feedback.rules()
    kb.observe("enabled", "interlock", enabled)
    kb.observe(symbol(i), "encoder", int(ok[0]))
    return dict(
        nearest=symbol(i),
        similarity=float(sim[0]),
        accepted=bool(ok[0]),
        threshold=dictionary.cuts[i] / SCALE,
        good=int(feedback.good[i]),
        bad=int(feedback.bad[i]),
        knowledge=kb,
    )


def lower_policy(dictionary, feedback, model, pixels=None, enabled=1):
    """Compile input -> hidden -> symbol -> learned rule table -> gate to a single program.

    Categorical IDs (1-based) and recognition flags are separate from the signed
    decision. A table lookup is equivalent to the mutually exclusive signed rules.
    """
    if (
        model_id(model) != dictionary.encoder
        or model.kind not in ("t3", "t3a3")
        or len(feedback.good) != len(dictionary.vectors)
        or model.dims[-2] != len(dictionary.vectors[0])
        or model.dims[-2] > 64
        or type(enabled) is not int
        or enabled not in (-1, 0, 1)
    ):
        raise ValueError("integer deployment requires matching encoders, dimensions and gate")
    dep = compile_model(model, pixels)
    if len(dep.regions) < 2:
        raise ValueError("missing hidden layer")
    start, dim = dep.regions[-2]
    old = dep.source.splitlines()
    last = next(
        i
        for i, v in enumerate(old)
        if v.startswith("; Layer ")
        and ", outputs " in v
        and v.startswith(f"; Layer {len(model.layers)},")
    )
    code = old[3:last]
    n = len(dictionary.vectors)
    centers = dep.words
    cuts = centers + n * dim
    table = cuts + n
    scores = table + n
    gate = scores + n
    init = [".width 27", f".ram {gate + 1}", ".overflow trap", f".word {gate} {enabled}"]
    for j, row in enumerate(dictionary.vectors):
        init.append(f".array {centers + j * dim} " + " ".join(map(str, row)))
    init.extend(
        [
            f".array {cuts} " + " ".join(map(str, dictionary.cuts)),
            f".array {table} " + " ".join(map(str, feedback.states())),
        ]
    )
    code.append("; Match learned latent directions")
    for j in range(n):
        code.extend([f"DOT {start}, {centers + j * dim}, {dim}", "ACC R4", f"ST R4, {scores + j}"])
    code.extend(
        [
            f"ARGMAX R1, {scores}, {n}",
            "ADDI R7, R1, 1",
            "OUT R7",
            "LI R2, 0",
            "LI R3, 0",
            f"ADDI R4, R1, {scores}",
            "LDX R4, R4",
            "JN R4, gate",
            "JZ R4, gate",
            "MUL R4, R4, R4",
            f"ADDI R5, R1, {cuts}",
            "LDX R5, R5",
            "MUL R5, R5, R5",
            f"DOT {start}, {start}, {dim}",
            "ACC R6",
            "MUL R6, R6, R5",
            "CMP R4, R6",
            "BLT gate",
            "LI R2, 1",
            f"ADDI R5, R1, {table}",
            "LDX R3, R5",
            "gate: OUT R2",
            f"LD R0, {gate}",
            "AND R8, R0, R3",
            "OUT R8",
            "HALT",
        ]
    )
    return "\n".join([*init, *code]) + "\n"
