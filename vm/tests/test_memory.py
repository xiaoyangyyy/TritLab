import random
import unittest

from tritlab.asm import assemble
from tritlab.memory import PackedRAM
from tritlab.numeric import Format, bounds, digits, pack_trits, tdot_exact
from tritlab.vm import VM


class Memory(unittest.TestCase):
    def test_cross_word_packing(self):
        rng = random.Random(911)
        for radix, widths in ((3, (3, 6, 9, 18, 27)), (2, (8, 16, 32, 64))):
            for w in widths:
                fmt = Format(radix, w)
                lo, hi = bounds(radix, w)
                expected = [rng.randint(lo, hi) for _ in range(83)]
                mem = PackedRAM.load(fmt, expected)
                self.assertEqual(mem[:], expected)
                for _i in range(500):
                    j = rng.randrange(len(mem))
                    mem[j] = expected[j] = rng.choice((lo, hi, 0, rng.randint(lo, hi)))
                    self.assertEqual(mem[max(0, j - 1) : j + 2], expected[max(0, j - 1) : j + 2])
                if radix == 3:
                    packed = pack_trits(t for x in expected for t in digits(x, w))
                else:
                    packed = b"".join(x.to_bytes(w // 8, "little", signed=True) for x in expected)
                self.assertEqual(bytes(mem), packed)
                self.assertEqual(PackedRAM.from_bytes(fmt, len(mem), packed).copy(), expected)

    def test_all_words(self):
        x = list(range(-9841, 9842))
        m = PackedRAM.load(Format(), x)
        self.assertEqual(m.copy(), x)
        self.assertEqual(m.nbytes, (19683 * 9 + 4) // 5)

    def test_bad_image(self):
        f = Format()
        for raw in (b"\0", b"\xf3\0", b"\x00\x51", b"\x00\x00\x01"):
            with self.assertRaises(ValueError):
                PackedRAM.from_bytes(f, 1, raw)
        m = PackedRAM(f, 3)
        with self.assertRaises(IndexError):
            m[-1] = 1
        with self.assertRaises(ValueError):
            m[0] = 9842
        self.assertEqual(m[:], [0, 0, 0])

    def test_undo_and_reset(self):
        for binary in (True, False):
            p = assemble(".word 0 13\nLI R0 74\nST R0 1\nHALT", binary=binary)
            v = VM(p, history=10, packed=True)
            before = bytes(v.mem)
            self.assertEqual(len(before), 486 if binary else 438)
            v.run()
            self.assertEqual(v.mem[:2], [13, 74])
            v.back()
            v.back()
            self.assertEqual(bytes(v.mem), before)
            v.reset({1: 77})
            self.assertEqual(v.mem[1], 77)
            self.assertEqual(bytes(v.reset().mem), before)

    def test_column_reduction(self):
        rng = random.Random(727)
        for n in (3, 6, 9, 18, 27):
            lo, hi = bounds(3, n)
            for size in (1, 3, 13, 243, 500):
                for _ in range(12):
                    a = [rng.randint(lo, hi) for j in range(size)]
                    b = rng.choices([-1, 0, 1], k=size)
                    self.assertEqual(tdot_exact(a, b, n), sum(x * w for x, w in zip(a, b)))
        for x in (2, -2):
            with self.assertRaises(ValueError):
                tdot_exact([0], [x], 9)
