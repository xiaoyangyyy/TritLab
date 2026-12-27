"""Compositional reasoning on three independently observed digit images."""

import itertools

import numpy as np

from .protocol import HOLDOUT, SETS, TRIALS

TRUTH = tuple(itertools.product((-1, 0, 1), repeat=3))


def completions(row):
    domains = [[False, True] if t == 0 else [t == 1] for t in row]
    choices = {(a and b) or c for a, b, c in itertools.product(*domains)}
    return 0 if len(choices) == 2 else (1 if choices.pop() else -1)


def tri_formula(values):
    a, b, c = values.T
    return np.maximum(np.minimum(a, b), c).astype(np.int8)


def two_rail(values):
    """Each proposition is represented with Boolean (valid, truth) bits."""

    def conj(x, y):
        k, u = x
        valid, v = y
        yes = k & u & valid & v
        no = (k & ~u) | (valid & ~v)
        return yes | no, yes

    def disj(x, y):
        k, u = x
        valid, v = y
        yes = (k & u) | (valid & v)
        no = k & ~u & valid & ~v
        return yes | no, yes

    a, b, c = [(v != 0, v == 1) for v in values.T]
    known, positive = disj(conj(a, b), c)
    return np.where(known, np.where(positive, 1, -1), 0).astype(np.int8)


def observed(index, labels, masks):
    return np.stack(
        [
            np.where(masks[:, i], np.where(np.isin(labels[index[:, i]], s), 1, -1), 0)
            for i, s in enumerate(SETS)
        ],
        axis=1,
    ).astype(np.int8)


def scenarios(labels, seed, *, training):
    rng = np.random.default_rng(35100 + seed + 1000 * int(training))
    rows = [r for r in TRUTH if not training or r not in HOLDOUT]
    count = TRIALS
    raw = np.repeat(np.array(rows, dtype=np.int8), count, axis=0)
    truth = np.repeat(np.array([completions(row) for row in rows], dtype=np.int8), count)
    unknown_combo = np.repeat(np.array([r in HOLDOUT for r in rows]), count)
    indices = np.zeros_like(raw, dtype=np.int32)
    for j, s in enumerate(SETS):
        for v in (-1, 1):
            pool = np.flatnonzero((labels < 8) & (np.isin(labels, s) == (v == 1)))
            loc = raw[:, j] == v
            indices[loc, j] = rng.choice(pool, size=loc.sum())
    masks = raw != 0
    if not np.array_equal(observed(indices, labels, masks), raw):
        raise AssertionError("incorrect composition sampling")
    order = rng.permutation(len(raw))
    return tuple(z[order] for z in (indices, masks, truth, unknown_combo, raw))


def neural_head(x, y, test, seed, epochs=32, width=48):
    """FP32 MLP with softmax loss. Last epoch fixed, no test labels."""
    rng = np.random.default_rng(78400 + seed)
    f = np.float32
    x = np.ascontiguousarray(x, dtype=f)
    test = np.ascontiguousarray(test, dtype=f)
    p = [
        rng.normal(0, 1 / np.sqrt(x.shape[1]), (x.shape[1], width)).astype(f),
        np.zeros(width, dtype=f),
        rng.normal(0, 1 / np.sqrt(width), (width, 3)).astype(f),
        np.zeros(3, dtype=f),
    ]
    m = [np.zeros_like(v) for v in p]
    u = [np.zeros_like(v) for v in p]
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        rate = 0.005 * (0.15 + 0.85 * (1 + np.cos(np.pi * epoch / epochs)) / 2)
        for pos in range(0, len(order), 128):
            take = order[pos : pos + 128]
            a = x[take]
            h = np.tanh(a @ p[0] + p[1])
            logits = h @ p[2] + p[3]
            g = np.exp(logits - logits.max(axis=1, keepdims=True))
            g /= g.sum(1, keepdims=True)
            g[np.arange(len(take)), y[take] + 1] -= 1
            g /= len(take)
            dh = (g @ p[2].T) * (1 - h * h)
            grads = [a.T @ dh, dh.sum(0), h.T @ g, g.sum(0)]
            step += 1
            alpha = f(rate * np.sqrt(1 - 0.999**step) / (1 - 0.9**step))
            for i, grad in enumerate(grads):
                m[i] *= 0.9
                m[i] += 0.1 * grad
                u[i] *= 0.999
                u[i] += 0.001 * grad * grad
                p[i] -= alpha * m[i] / (np.sqrt(u[i]) + f(1e-8))
    logits = np.tanh(test @ p[0] + p[1]) @ p[2] + p[3]
    if not np.isfinite(logits).all():
        raise ArithmeticError("non-finite output")
    return (logits.argmax(1) - 1).astype(np.int8)


def assess(y, pred):
    truth = y != 0
    known = pred != 0
    cm = np.zeros((3, 3), np.int32)
    np.add.at(cm, (y + 1, pred + 1), 1)
    return dict(
        accuracy=float((y == pred).mean()),
        known_coverage=float(known[truth].mean()),
        false_certainty=float(known[~truth].mean()),
        false_release=float((pred[y == -1] == 1).mean()),
        confusion=cm.tolist(),
        n=len(y),
    )


def features(state, h, pred):
    idx, mask, *_ = state
    embedding = h[idx].astype(np.float32) * mask[:, :, None]
    amount = np.sqrt((embedding**2).mean(2, keepdims=True))
    embedding = embedding / np.maximum(amount, 0.00001)
    latent = np.concatenate([embedding.reshape(len(idx), -1), mask], axis=1)
    atoms = observed(idx, pred, mask)
    bits = np.concatenate([mask, atoms == 1], axis=1)
    return latent, bits, atoms


def reasoning(train_set, test_set, train_h, test_h, train_pred, test_pred, seed):
    tr = features(train_set, train_h, train_pred)
    te = features(test_set, test_h, test_pred)
    _, _, y, ood, raw = test_set
    heads = {
        k: neural_head(tr[j], train_set[2], te[j], seed) for j, k in enumerate(("hidden_nn", "bits_nn"))
    }
    heads["closed"] = tri_formula(np.where(te[2] == 0, -1, te[2]))
    heads["rules"] = tri_formula(te[2])
    heads["bits"] = two_rail(te[2])
    if not np.array_equal(heads["rules"], heads["bits"]):
        raise AssertionError("binary mask baseline differs")
    if not np.array_equal(tri_formula(raw), y) or not np.array_equal(two_rail(raw), y):
        raise AssertionError("grounding-free formula mismatch")
    data = {
        key: {
            name: assess(y[m], p[m])
            for name, m in (("all", np.ones_like(ood, dtype=bool)), ("seen", ~ood), ("held", ood))
        }
        for key, p in heads.items()
    }
    return data, dict(**heads, target=y, holdout=ood, observed=te[2])
