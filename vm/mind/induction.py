"""Constrained rule induction from trit-valued observations and outcomes."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .knowledge import Knowledge
from .reason import TRUTH, observed, scenarios

INPUTS = ("credential", "seal", "override")


def candidates():
    """There is no target formula parameter and no test data in this search."""
    for pair in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        for ops in product(("all", "any"), repeat=2):
            for signs in product((1, -1), repeat=3):
                yield Definition(pair, ops, signs)


@dataclass(frozen=True)
class Definition:
    order: tuple
    operators: tuple
    polarity: tuple

    def predict(self, x):
        a, b, c = (x[:, i] * self.polarity[i] for i in self.order)
        one, two = (np.minimum if k == "all" else np.maximum for k in self.operators)
        return two(one(a, b), c)

    def export(self, names=INPUTS, goal="release"):
        def atom(i):
            return names[i] if self.polarity[i] == 1 else {"not": names[i]}

        a, b, c = map(atom, self.order)
        one, two = self.operators
        return Knowledge(
            list(names), [dict(id="induced", head=goal, expr={two: [{one: [a, b]}, c]})], goal
        )


def induce(x, y):
    """Choose by training error; count identical optima for interpretability."""
    x = np.asarray(x)
    y = np.asarray(y)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or y.shape != (len(x),)
        or len(y) == 0
        or not all(
            np.issubdtype(a.dtype, np.signedinteger) and np.isin(a, (-1, 0, 1)).all() for a in (x, y)
        )
    ):
        raise ValueError("expected three trits per observation, and one signed trit outcome")
    choices = list(candidates())
    errors = [int((c.predict(x) != y).sum()) for c in choices]
    best = min(errors)
    winners = [c for c, e in zip(choices, errors, strict=True) if e == best]
    truth = np.asarray(TRUTH, dtype=np.int8)
    signatures = {tuple(c.predict(truth)) for c in winners}
    return winners[0], dict(
        candidates=len(choices),
        n=len(x),
        mistakes=best,
        optima=len(winners),
        distinct_functions=len(signatures),
    )


def infer_from_perception(model, seed):
    """Generate training predicates and training outcomes. The six held-out cases stay excluded."""
    from tritlab.train import Kernel

    from .protocol import transfer_data

    x, y, _ = transfer_data()
    idx, mask, target, _, _ = scenarios(y, seed, training=True)
    atoms = observed(idx, Kernel(model)(x).argmax(1), mask)
    return induce(atoms, target)
