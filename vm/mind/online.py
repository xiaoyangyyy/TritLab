"""Action learning from paid feedback. Solvers receive training features and queried labels only."""

import numpy as np

from .protocol import BUDGETS, RATE
from .symbols import Feedback, normalize


def positive_classes(seed):
    generator = np.random.default_rng(19000 + seed)
    return sorted([*map(int, generator.choice(8, 4, replace=False)), int(generator.choice([8, 9]))])


def outcome(y, seed):
    return np.where(np.isin(y, positive_classes(seed)), 1, -1).astype(np.int8)


def uniform_order(n, seed):
    return np.random.default_rng(55000 + seed).permutation(n)


def logistic(train_x, labels, test_x):
    """FP32 regularized logistic unit on a frozen encoder. IRLS from a neutral prior."""
    if not len(labels):
        return np.zeros(len(test_x), dtype=np.float32)
    x = np.column_stack((train_x, np.full(len(labels), 0.4))).astype(np.float32)
    y = np.asarray(labels > 0, dtype=np.float32)
    w = np.zeros(x.shape[1], np.float32)
    reg = 0.2
    eye = np.eye(len(w), dtype=np.float32) * reg
    for _ in range(12):
        z = x @ w
        p = 1 / (1 + np.exp(-z.clip(-25, 25)))
        h = x.T @ (x * (p * (1 - p))[:, None]) + eye
        g = x.T @ (p - y) + w * reg
        d = np.linalg.solve(h, g)
        w -= d
        if np.max(np.abs(d)) < 1e-5:
            break
    return np.tanh(0.5 * (np.asarray(test_x, dtype=np.float32) @ w[:-1] + 0.4 * w[-1]))


def knn(train_x, labels, test_x):
    if not len(labels):
        return np.zeros(len(test_x), dtype=float)
    sim = test_x @ train_x.T
    k = min(5, len(labels))
    idx = np.argsort(-sim, axis=1, kind="stable")[:, :k]
    return labels[idx].sum(1) / (k + 2.0)


def active_symbols(assignments, order):
    """Coverage sampling. No action labels are read in constructing this queue."""
    labels = assignments[order]
    groups = [order[labels == v].tolist() for v in np.unique(labels)]
    groups.sort(key=lambda g: -len(g))
    return np.array([g[t] for t in range(max(map(len, groups))) for g in groups if t < len(g)])


def active_logits(x, y, order):
    # Uncertainty sampling in batches. Ties use the common shuffled order.
    chosen = []
    left = order.copy()
    for _ in range(0, max(BUDGETS), 8):
        if chosen:
            conf = np.abs(logistic(x[chosen], y[chosen], x[left]))
            left = left[np.argsort(conf, kind="stable")]
        chosen.extend(left[:8])
        left = left[8:]
    return np.array(chosen, dtype=np.int64)


def open_decisions(scores, cost=2):
    goal = (cost - 1) / (cost + 1)
    return np.where(np.abs(scores) > goal, np.sign(scores), 0).astype(np.int8)


def act_stats(y, acts):
    hit = int((y == acts).sum())
    missed = int((acts == 0).sum())
    n = len(y)
    errors = n - hit - missed
    return dict(
        correct=hit,
        wrong=errors,
        defer=missed,
        coverage=(n - missed) / n,
        precision=hit / (n - missed) if missed != n else None,
        utility=(hit - 2 * errors) / n,
    )


def metrics(y, scores, novel, tie, rate=RATE):
    if not np.all(np.isfinite(scores)) or np.max(abs(scores)) > 1.00001:
        raise ValueError("invalid confidence")
    pred = np.where(scores < 0, -1, 1).astype(np.int8)
    good = pred == y
    order = np.lexsort((tie, -np.abs(scores)))
    keep = np.zeros(len(y), bool)
    keep[order[: round(len(y) * rate)]] = True
    fixed = act_stats(y, pred * keep)
    natural = act_stats(y, open_decisions(scores))
    return dict(
        accuracy=float(good.mean()),
        old=float(good[~novel].mean()),
        novel=float(good[novel].mean()),
        brier=float(np.mean((scores - y) ** 2) / 4),
        fixed=fixed,
        natural=natural,
        forced_utility=float((good.sum() - 2 * (~good).sum()) / len(y)),
        cost_sensitivity={
            str(c): float((np.where(good, 1, -c) * (open_decisions(scores, c) != 0)).mean())
            for c in (1, 2, 4)
        },
    )


def feedback_scores(d, train_ids, test_ids, take, y):
    evidence = Feedback(len(d.vectors))
    evidence.update(train_ids[take], y[take])
    return evidence.margin[test_ids], evidence


def learn(x, y, test_x, test_y, book, fixed_book, seed):
    """Simulate checkpoints without allowing predictions to influence the training protocol."""
    target = outcome(y, seed)
    idx, _, _ = book.recognize(x)
    ti, _, valid = book.recognize(test_x)
    fx, _, _ = fixed_book.recognize(x)
    ft, _, _ = fixed_book.recognize(test_x)
    x = normalize(x)
    test_x = normalize(test_x)
    order = uniform_order(len(x), seed)
    active = active_symbols(idx, order)
    active_head = active_logits(x, target, order)
    tie = np.random.default_rng(95000 + seed).permutation(len(test_x))
    # No test target, test prediction or test margin is used to choose a query.
    gold = outcome(test_y, seed)
    result = {}
    audit = {}
    for n in BUDGETS:
        seen = order[:n]
        picks = active_head[:n]
        sym, evidence = feedback_scores(book, idx, ti, seen, target)
        balanced, _ = feedback_scores(book, idx, ti, active[:n], target)
        equal, _ = feedback_scores(fixed_book, fx, ft, seen, target)
        scores = {
            "head": logistic(x[seen], target[seen], test_x),
            "knn": knn(x[seen], target[seen], test_x),
            "symbols": sym,
            "guarded": np.where(valid, sym, 0.0),
            "equal24": equal,
            "query_symbols": balanced,
            "query_head": logistic(x[picks], target[picks], test_x),
        }
        if n == 32:
            frozen = {k: v.copy() for k, v in scores.items() if k in ("symbols", "head")}
        if n > 32:
            scores.update({"frozen_" + k: v for k, v in frozen.items()})
        if not np.array_equal(
            np.where(valid, evidence.states()[ti], 0), open_decisions(scores["guarded"])
        ):
            raise AssertionError("Bayesian and integer policies differ")
        result[str(n)] = {k: metrics(gold, v, test_y >= 8, tie) for k, v in scores.items()}
        if n in (32, 128, 512):
            audit.update({f"{k}_{n}": v.astype(np.float64) for k, v in scores.items()})
    audit.update(
        dict(
            query_order=order[:512],
            symbol_queue=active[:512],
            head_queue=active_head[:512],
            target=gold,
            near=ti,
            accepted=valid,
            tie=tie,
            train_idx=idx,
            feedback=target,
        )
    )
    return result, audit


def auc(positive, scores):
    """Pairwise ranking probability including half credit for ties."""
    a = scores[positive]
    b = np.sort(scores[~positive])
    return float((np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).mean() / (2 * len(b)))


def ari(truth, cluster):
    mat = np.zeros((int(truth.max() + 1), int(cluster.max() + 1)), dtype=np.int64)
    np.add.at(mat, (truth, cluster), 1)

    def pairs(x):
        return float((x * (x - 1) // 2).sum())

    base = pairs(mat.sum(1))
    pred = pairs(mat.sum(0))
    mean = base * pred / (len(truth) * (len(truth) - 1) / 2)
    diff = 0.5 * (base + pred) - mean
    return (pairs(mat) - mean) / diff if diff else 1.0


def measure_discovery(before, after, x, y):
    b, sim, keep = before.recognize(x)
    a, nsim, ok = after.recognize(x)
    new = y >= 8
    return dict(
        n_before=len(before.vectors),
        n_after=len(after.vectors),
        added=len(after.vectors) - len(before.vectors),
        auc=auc(new, -sim),
        old_reject=float(1 - keep[~new].mean()),
        new_reject=float(1 - keep[new].mean()),
        old_reject_after=float(1 - ok[~new].mean()),
        new_reject_after=float(1 - ok[new].mean()),
        old_reassigned=float((a[~new] != b[~new]).mean()),
        new_to_fresh=float((a[new] >= after.first).mean()),
        old_to_fresh=float((a[~new] >= after.first).mean()),
        ari_before=ari(y, b),
        ari_after=ari(y, a),
        old_ari_before=ari(y[~new], b[~new]),
        old_ari_after=ari(y[~new], a[~new]),
        new_ari_after=ari(y[new], a[new]),
    )
