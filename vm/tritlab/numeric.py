"""Balanced ternary. Internal digit order is least significant first."""

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

ALPHABET = "-0+"
TRITS = (-1, 0, 1)


class Logic(Enum):
    FALSE = -1
    UNKNOWN = 0
    TRUE = 1

    def __invert__(self):
        return Logic(-self.value)

    def __and__(self, other):
        if not isinstance(other, Logic):
            return NotImplemented
        return Logic(min(self.value, other.value))

    def __or__(self, other):
        if not isinstance(other, Logic):
            return NotImplemented
        return Logic(max(self.value, other.value))

    def __bool__(self):
        raise TypeError("Use an explicit three-way decision")


class Weight(Enum):
    INHIBIT = -1
    OFF = 0
    EXCITE = 1


class Reward(Enum):
    WORSE = -1
    TIE = 0
    BETTER = 1


def check_trit(x):
    if type(x) is not int or x not in TRITS:
        raise ValueError(f"expected a trit, got {x!r}")
    return x


def limit(width):
    if type(width) is not int or not 1 <= width <= 162:
        raise ValueError("expected width in 1..162")
    return (3**width - 1) // 2


def digits(x, width=9):
    """Exact conversion. A field truncation must be requested separately."""
    m = limit(width)
    if type(x) is not int or not -m <= x <= m:
        raise ValueError(f"{x!r} does not fit {width} trits")
    out = []
    for _ in range(width):
        x, r = divmod(x + 1, 3)
        out.append(r - 1)
    return tuple(out)


def number(ds):
    x = 0
    for t in reversed(ds):
        x = 3 * x + check_trit(t)
    return x


def encode(x, width=9):
    return "".join(ALPHABET[t + 1] for t in reversed(digits(x, width)))


def decode(s):
    if not isinstance(s, str) or not s or len(s) > 162:
        raise ValueError("invalid balanced literal length")
    return number(tuple(ALPHABET.index(c) - 1 for c in reversed(s)))


def full_add(a, b, carry=0):
    """Return (sum trit, signed carry out)."""
    v = check_trit(a) + check_trit(b) + check_trit(carry)
    c = (v + 1) // 3
    return v - 3 * c, c


def ripple(a, b, carry=0):
    if not a or len(a) != len(b):
        raise ValueError("digit vectors must have the same nonzero width")
    out = []
    for x, y in zip(a, b):
        t, carry = full_add(x, y, carry)
        out.append(t)
    return tuple(out), carry


def add_exact(a, b, width=9):
    ds, c = ripple(digits(a, width), digits(b, width))
    return number(ds + (c,))


def mul_exact(a, b, width=9):
    """Schoolbook trit multiplication with column normalization, double width."""
    left, right = digits(a, width), digits(b, width)
    cols = [0] * (2 * width)
    for i, x in enumerate(left):
        if x:
            for j, y in enumerate(right):
                cols[i + j] += x * y
    carry = 0
    for i, t in enumerate(cols):
        v = t + carry
        carry = (v + 1) // 3
        cols[i] = v - 3 * carry
    assert not carry
    return number(cols)


@lru_cache(maxsize=512)
def _cached_digits(x, width):
    return digits(x, width)


def tdot_exact(xs, weights, width):
    """Sum signed columns and propagate carries once. No word multiplication."""
    if len(xs) != len(weights):
        raise ValueError("vector length mismatch")
    cols = [0] * width
    for x, w in zip(xs, weights):
        check_trit(w)
        if w and x:
            ds = _cached_digits(x, width)
            if w > 0:
                for j, t in enumerate(ds):
                    cols[j] += t
            else:
                for j, t in enumerate(ds):
                    cols[j] -= t
    carry = 0
    for j, v in enumerate(cols):
        carry, t = divmod(v + carry + 1, 3)
        cols[j] = t - 1
    while carry:
        carry, t = divmod(carry + 1, 3)
        cols.append(t - 1)
    return number(cols)


def div0(n, d):
    """Integer division toward zero, including wide accumulators."""
    if d == 0:
        raise ZeroDivisionError("division by zero")
    return (-1 if (n < 0) != (d < 0) else 1) * (abs(n) // abs(d))


def nearest(n, d):
    """Round to nearest integer, halves away from zero."""
    if d <= 0:
        raise ValueError("positive denominator required")
    return (-1 if n < 0 else 1) * ((abs(n) + d // 2) // d)


def sign(x):
    return (x > 0) - (x < 0)


def pack_trits(seq):
    """Five little-endian radix-3 digits per byte. Pad with code 0."""
    out = bytearray()
    v = 0
    n = 0
    for t in seq:
        v += (check_trit(t) + 1) * 3**n
        n += 1
        if n == 5:
            out.append(v)
            n = v = 0
    if n:
        out.append(v)
    return bytes(out)


def unpack_trits(buf, count):
    if type(count) is not int or count < 0 or len(buf) != (count + 4) // 5:
        raise ValueError("wrong trit stream length")
    out = []
    for v in buf:
        for _ in range(min(5, count - len(out))):
            v, t = divmod(v, 3)
            out.append(t - 1)
        if v:
            raise ValueError("invalid trit byte or nonzero padding")
    return tuple(out)


@lru_cache(maxsize=64)
def bounds(radix, width):
    if radix == 3:
        m = limit(width)
        return -m, m
    if radix == 2 and 1 <= width <= 128:
        return -(1 << (width - 1)), (1 << (width - 1)) - 1
    raise ValueError("invalid radix or width")


@dataclass(frozen=True)
class Format:
    radix: int = 3
    width: int = 9
    overflow: str = "wrap"

    def __post_init__(self):
        if type(self.radix) is not int or type(self.width) is not int:
            raise ValueError("integer format required")
        bounds(self.radix, self.width)
        if self.overflow not in ("wrap", "sat", "trap"):
            raise ValueError("overflow must be wrap, sat, or trap")

    def narrow(self, x, wide=False):
        if type(x) is not int:
            raise ValueError("integer required")
        lo, hi = bounds(self.radix, self.width * (2 if wide else 1))
        if lo <= x <= hi:
            return x, 0
        flag = 1 if x > hi else -1
        if self.overflow == "trap":
            raise OverflowError(f"{x} outside [{lo}, {hi}]")
        if self.overflow == "sat":
            return (hi if flag > 0 else lo), flag
        return (x - lo) % (hi - lo + 1) + lo, flag

    def display(self, x, wide=False):
        n = self.width * (2 if wide else 1)
        if self.radix == 3:
            return encode(x, n)
        if not bounds(2, n)[0] <= x <= bounds(2, n)[1]:
            raise ValueError("binary value out of range")
        return f"{x % (1 << n):0{n}b}"
