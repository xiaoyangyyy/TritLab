"""Packed data memory. A word can start in the middle of a base-243 byte."""

import operator

from .numeric import Format, bounds


class PackedRAM:
    """Fixed size, mutable sequence of signed words. No expanded shadow array.

    Ternary cells are packed across word boundaries. For example 9-trit
    words 0 and 1 share byte 1. Binary uses two's complement, little endian.
    """

    def __init__(self, fmt: Format, words: int):
        if type(words) is not int or not 1 <= words <= 1_000_000:
            raise ValueError("invalid word count")
        if fmt.radix == 2 and fmt.width not in (8, 16, 32, 64):
            raise ValueError("binary RAM requires whole bytes")
        self.fmt = fmt
        self.count = words
        self.lo, self.hi = bounds(fmt.radix, fmt.width)
        self.span = self.hi - self.lo + 1
        self.stride = fmt.width // 8 if fmt.radix == 2 else 0
        if self.stride:
            self.buf = bytearray(self.stride * words)
        else:
            # Trit zero is code 1, so five zero trits are decimal 121.
            n = words * fmt.width
            self.buf = bytearray([121]) * (n // 5)
            if n % 5:
                self.buf.append((3 ** (n % 5) - 1) // 2)
            self.windows = tuple((3**k, (k + fmt.width + 4) // 5) for k in range(5))

    @classmethod
    def load(cls, fmt, values):
        ram = cls(fmt, len(values))
        if ram.stride:
            for i, x in enumerate(values):
                ram[i] = x
            return ram
        # Concatenate offset-binary ternary codes and flush complete groups.
        out = bytearray()
        power = 1
        acc = 0
        for x in values:
            ram._check(x)
            acc += (x - ram.lo) * power
            power *= ram.span
            while power >= 243:
                acc, digit = divmod(acc, 243)
                out.append(digit)
                power //= 243
        if power > 1:
            out.append(acc)
        ram.buf = out
        return ram

    @classmethod
    def from_bytes(cls, fmt, words, blob):
        ram = cls(fmt, words)
        if len(blob) != len(ram.buf):
            raise ValueError("invalid memory image length")
        if not ram.stride:
            if any(x >= 243 for x in blob):
                raise ValueError("unused ternary byte value")
            pad = (words * fmt.width) % 5
            if pad and blob[-1] >= 3**pad:
                raise ValueError("noncanonical padding")
        ram.buf[:] = blob
        return ram

    @property
    def nbytes(self):
        return len(self.buf)

    def __len__(self):
        return self.count

    def __bytes__(self):
        return bytes(self.buf)

    def copy(self):
        """Return an independent, expanded list for trace comparisons."""
        return self[:]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.count))]
        i = operator.index(index)
        if not 0 <= i < self.count:
            raise IndexError(index)
        if self.stride:
            start = i * self.stride
            return int.from_bytes(self.buf[start : start + self.stride], "little", signed=True)
        start, offset = divmod(i * self.fmt.width, 5)
        shift, n = self.windows[offset]
        value = 0
        for j in range(start + n - 1, start - 1, -1):
            value = value * 243 + self.buf[j]
        return (value // shift) % self.span + self.lo

    def _check(self, value):
        if type(value) is not int or not self.lo <= value <= self.hi:
            raise ValueError("word out of range")

    def __setitem__(self, index, value):
        i = operator.index(index)
        if not 0 <= i < self.count:
            raise IndexError(index)
        self._check(value)
        if self.stride:
            start = i * self.stride
            self.buf[start : start + self.stride] = value.to_bytes(self.stride, "little", signed=True)
            return
        start, offset = divmod(i * self.fmt.width, 5)
        shift, n = self.windows[offset]
        block = 0
        for j in range(start + n - 1, start - 1, -1):
            block = block * 243 + self.buf[j]
        # Replace just the target field and preserve both neighbors.
        block += ((value - self.lo) - (block // shift) % self.span) * shift
        for j in range(start, start + n):
            block, self.buf[j] = divmod(block, 243)
