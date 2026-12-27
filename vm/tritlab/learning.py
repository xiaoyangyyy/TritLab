"""Small reproducible action replay experiment for the pure Python VM."""

import random
from dataclasses import dataclass
from itertools import product

from .asm import assemble
from .numeric import Logic, Reward, Weight, sign
from .vm import VM


@dataclass(frozen=True)
class Case:
    evidence: Logic
    x: tuple[int, int, int]
    delta: int  # Observed difference C - B from a synthetic paired replay


def cases(n, seed, noise=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        e = Logic(rng.choice([-1, 0, 1, 1, 1, 1]))
        x = tuple(rng.randint(-6, 6) for i in range(3))
        delta = x[0] - x[1] + x[2] + rng.randint(-noise, noise)
        out.append(Case(e, x, delta))
    return out


def score(x, w):
    return sum(p * t.value for p, t in zip(x, w))


def replay(data, w, cap):
    if not 0 <= cap <= len(data):
        raise ValueError("switch budget outside dataset")
    eligible = [(score(c.x, w), i) for i, c in enumerate(data) if c.evidence is Logic.TRUE]
    choices = sorted([(s, i) for s, i in eligible if s > 0], key=lambda p: (-p[0], p[1]))[:cap]
    benefits = [data[i].delta for s, i in choices]
    signs = [Reward(sign(d)) for d in benefits]
    return dict(
        weights=[t.value for t in w],
        total=len(data),
        unknown=sum(c.evidence is Logic.UNKNOWN for c in data),
        rejected=sum(c.evidence is Logic.FALSE for c in data),
        stayed=len(eligible) - len(choices),
        switched=len(choices),
        budget=cap,
        better=signs.count(Reward.BETTER),
        worse=signs.count(Reward.WORSE),
        ties=signs.count(Reward.TIE),
        gain=sum(benefits),
    )


def fit():
    train, test = cases(1024, 11, 4), cases(512, 12, 4)
    baseline = (Weight.EXCITE, Weight.INHIBIT, Weight.OFF)
    fitted = max(product(Weight, repeat=3), key=lambda w: replay(train, w, 153)["gain"])
    # Validate raw decision signs with VM before imposing the global top-K budget.
    p = assemble("""LD R0 0
        JP R0 eligible
        OUT R0
        HALT
        eligible: TDOT 1 4 3
        ACC R1
        SIGN R2 R1
        OUT R2
        HALT""")
    vm = VM(p)
    for w in (baseline, fitted):
        for c in test:
            expected = sign(score(c.x, w)) if c.evidence is Logic.TRUE else c.evidence.value
            x = [c.evidence.value, *c.x, *(t.value for t in w)]
            if vm.reset(dict(enumerate(x))).run().out != [expected]:
                raise AssertionError("symbolic gate disagreement")
    return dict(
        synthetic=True,
        search=27,
        training=len(train),
        vm_checked=len(test) * 2,
        original=replay(test, baseline, 76),
        learned=replay(test, fitted, 76),
    )
