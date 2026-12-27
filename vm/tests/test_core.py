import itertools
import random
import struct
import unittest as u
import zlib
from pathlib import Path

from tritlab import rom
from tritlab.asm import ISA, AsmError, Instr, Program, assemble
from tritlab.numeric import (
    TRITS,
    Format,
    Logic,
    Reward,
    Weight,
    add_exact,
    bounds,
    decode,
    digits,
    div0,
    encode,
    full_add,
    limit,
    mul_exact,
    nearest,
    number,
    pack_trits,
    unpack_trits,
)
from tritlab.vm import VM, Budget, Fault

ROOT = Path(__file__).resolve().parents[1]


def run(src, exact=False, **kw):
    return VM(assemble(src, **kw), exact=exact).run()


class Numbers(u.TestCase):
    def test_all_nine(self):
        for i in range(-9841, 9842):
            t = encode(i)
            self.assertEqual(len(t), 9)
            self.assertEqual(decode(t), i)
            self.assertEqual(sum(x * 3**j for j, x in enumerate(digits(i))), i)
            self.assertEqual(t.translate(str.maketrans("+-", "-+")), encode(-i))

    def test_adder(self):
        for a, b, c in itertools.product(TRITS, repeat=3):
            x, y = full_add(a, b, c)
            self.assertIn(x, TRITS)
            self.assertIn(y, TRITS)
            self.assertEqual(x + 3 * y, a + b + c)

    def test_signed_and_wide(self):
        rng = random.Random(42)
        for n in (3, 6, 9, 18, 27, 54):
            m = limit(n)
            for x in (-m, 0, m, 1, -1, *[rng.randint(-m, m) for _ in range(25)]):
                for y in (-m, m, 0, rng.randint(-m, m)):
                    self.assertEqual(add_exact(x, y, n), x + y)
                    self.assertEqual(mul_exact(x, y, n), x * y)
                    self.assertEqual(number(digits(x, n)), x)
                    if y:
                        q = div0(x, y)
                        self.assertLess(abs(x - y * q), abs(y))
                        self.assertEqual(
                            nearest(x, abs(y)),
                            (1 if x >= 0 else -1) * ((2 * abs(x) + abs(y)) // (2 * abs(y))),
                        )

    def test_all_packed_bytes(self):
        for i in range(243):
            b = bytes([i])
            self.assertEqual(pack_trits(unpack_trits(b, 5)), b)
        for i in range(243, 256):
            with self.assertRaises(ValueError):
                unpack_trits(bytes([i]), 5)
        for n in range(1, 5):
            with self.assertRaises(ValueError):
                unpack_trits(bytes([3**n]), n)
        with self.assertRaises(ValueError):
            unpack_trits(b"123", 5)
        self.assertEqual(unpack_trits(b"", 0), ())

    def test_input_validation(self):
        for func, args in [
            (encode, (9842,)),
            (digits, (False,)),
            (decode, ("0t",)),
            (decode, ("",)),
            (pack_trits, ([True],)),
            (full_add, (1, 2)),
            (number, ([0, 7],)),
            (nearest, (1, -1)),
            (Format, (3, 9, "bogus")),
        ]:
            with self.assertRaises(ValueError):
                func(*args)

    def test_format(self):
        for radix, n in ((3, 9), (2, 16), (3, 18), (2, 64)):
            lo, hi = bounds(radix, n)
            for x, wrap, sat, ov in [(lo - 1, hi, lo, -1), (hi + 1, lo, hi, 1)]:
                self.assertEqual(Format(radix, n).narrow(x), (wrap, ov))
                self.assertEqual(Format(radix, n, "sat").narrow(x), (sat, ov))
                with self.assertRaises(OverflowError):
                    Format(radix, n, "trap").narrow(x)
        self.assertEqual(Format(2, 8).display(-1), "11111111")

    def test_logic(self):
        self.assertNotEqual(Logic.UNKNOWN, Weight.OFF)
        self.assertNotEqual(Reward.TIE, Logic.UNKNOWN)
        with self.assertRaises(TypeError):
            bool(Logic.TRUE)
        for x, y in itertools.product(TRITS, repeat=2):
            a, b = Logic(x), Logic(y)
            self.assertEqual(~(a & b), ~a | ~b)
            self.assertEqual((a & b).value, min(x, y))
            self.assertEqual((a | b).value, max(x, y))


class Assembler(u.TestCase):
    def test_example_roundtrip(self):
        for f in (ROOT / "examples").glob("*.tasm"):
            p = assemble(f.read_text(encoding="utf8"))
            with self.subTest(f=f.name):
                b = rom.dumps(p)
                self.assertEqual(rom.dumps(rom.loads(b)), b)
                self.assertEqual(rom.dumps(assemble(p.listing())), b)
                self.assertEqual(
                    VM(p).run().state(True), VM(rom.loads(b), exact=True).run().state(True)
                )

    def test_reject_invalid(self):
        for bad in (
            "",
            "NOP R0",
            "WHATEVER",
            "LI R9,0",
            "LI R1, 9842",
            "JMP end\nend:",
            "LI R0, 0t2",
            "A: nop\na: halt",
            "R1: HALT",
            "JMP n",
            ".word -1 1\nhalt",
            ".ram 9843\nhalt",
            ".word 0 1\n.word 0 1\nhalt",
            ".width 4\nhalt",
            "LD R0, -1",
            "LI R1,0,",
            "LDX R0,,R1",
            "ACT R0 1 0 7",
            "DOT 0 242 2",
            "ARGMAX R0 243 1",
            "ARGMAX R0 0 0",
            ".entry -1\nhalt",
            ".width 3\n.word 0 14\nhalt",
            "SHL R0 R1 10",
            ".const r0 0\nhalt",
            ".ram 42\n.ram 3\nhalt",
            "jmp 2\nHALT",
        ):
            with self.subTest(src=bad), self.assertRaises(ValueError):
                assemble(bad)

    def test_immutable_layout_validation(self):
        with self.assertRaises(AsmError):
            Program(Format(), 4, (Instr("LI", (1, 10000)),))

    def test_labels_directives(self):
        v = run("""\ufeff.const START 0x1
                 .ram 12
                 .entry go
                 .array START 0t+0- 0t+-- 20 ; hello
                 NOP
             Go: ld r0, START
                 LD R1, 2 # 5
                 ADD R2, R0, R1
                 out r2
                 halt""")
        self.assertEqual(v.out, [13])
        self.assertEqual(v.steps, 5)

    def test_corruption(self):
        raw = rom.dumps(assemble("li r1 42\nhalt"))
        for n in range(len(raw)):
            bad = bytearray(raw)
            bad[n] ^= 1
            with self.assertRaises(ValueError):
                rom.loads(bad)
            with self.assertRaises(ValueError):
                rom.loads(raw[:n])
        header = raw[: rom.HEADER.size]
        for bad in (header + b"\xff" + raw[len(header) + 1 : -4], raw[:-4] + b"\0", raw[:-5]):
            with self.assertRaises(ValueError):
                rom.loads(bad + struct.pack("<I", zlib.crc32(bad)))


class CPU(u.TestCase):
    def test_examples(self):
        for name, out in dict(
            add=[13],
            sum=[45],
            decision=[1],
            overflow=[-9841],
            factorial=[5040],
            fixed=[28],
            wide=[6000],
            logic=[0, 1, 0, 0, -1],
        ).items():
            src = (ROOT / "examples" / f"{name}.tasm").read_text(encoding="utf8")
            self.assertEqual(run(src).out, out)

    def test_unknown_skips(self):
        p = assemble((ROOT / "examples/decision.tasm").read_text(encoding="utf8"))
        for x in TRITS:
            v = VM(p).reset({0: x})
            visited = []
            v.run(observer=lambda vm, ins, visited=visited: visited.append(ins.op))
            self.assertEqual(v.out, [x])
            self.assertEqual("TDOT" in visited, x == 1)

    def test_signed_division(self):
        for x, y in itertools.product((-10, 10), (-3, 3)):
            v = run(f"LI R0 {x}\nLI R1 {y}\nDIV R2 R0 R1\nMOD R3 R0 R1\nHALT")
            self.assertEqual(v.r[2], int(x / y))
            self.assertEqual(v.r[3], x - y * int(x / y))

    def test_shifts_and_extrema(self):
        src = """LI R0 -8
        SHR R1 R0 1
        SHL R2 R1 2
        ABS R3 R0
        MIN R4 R3 R0
        MAX R5 R0 R3
        MOV R6 R2
        NEG R7 R6
        SUB R8 R7 R0
        HALT"""
        self.assertEqual(run(src, True).r, [-8, -2, -18, 8, -8, 8, -18, 18, 26])
        self.assertEqual(run(src, binary=True).r, [-8, -4, -16, 8, -8, 8, -16, 16, 24])

    def test_ov_wrap_sat_trap(self):
        for x, step in ((9841, 1), (-9841, -1)):
            src = f"li r0 {x}\naddi r0 r0 {step}\nhalt"
            v = run(src)
            self.assertEqual((v.r[0], v.ov, v.sticky), (-x, step, True))
            v = run(src, overflow="sat")
            self.assertEqual(v.r[0], x)
            with self.assertRaises(Fault):
                run(src, overflow="trap")
        v = run("li r0 9841\naddi r0 r0 1\nCLV\nhalt")
        self.assertEqual((v.ov, v.sticky), (0, False))

    def test_binary(self):
        v = run("LI R0,-32768\nNEG R1 R0\nHALT", binary=True)
        self.assertEqual((v.r[1], v.ov), (-32768, 1))
        v = run("LI R0,32767\nADDI R1 R0 1\nHALT", binary=True, overflow="sat")
        self.assertEqual((v.r[1], v.ov), (32767, 1))

    def test_wide_overflow(self):
        for mode, n, expect in (("sat", 9, 193710244), ("wrap", 9, 3 * 9841**2 - 3**18)):
            src = f""".width {n}
            LI R0,9841
            CLR
            MAC R0,R0
            MAC R0,R0
            MAC R0,R0
            HALT"""
            for exact in (True, False):
                v = run(src, exact, overflow=mode)
                self.assertEqual((v.acc, v.ov), (expect, 1))
            with self.assertRaises(Fault):
                run(src, overflow="trap")

    def test_dot_and_act(self):
        for exact in (True, False):
            v = run(
                """.array 0 4 -3 1 1 0 -1
            DOT 0 3 3
            ACT R0 1 2 3
            TDOT 0 3 3
            BIAS 1
            ACC R1
            LI R2 -5
            SETACC R2
            ACT R3 1 2 7
            ACT R4 1 2 2
            ARGMAX R5 2 4
            HALT""",
                exact,
            )
            self.assertEqual(v.r[:6], [2, 0, -5, -3, -2, 0])

    def test_fault_atomicity(self):
        for bad in (
            "DIV R2 R0 R1",
            "MOD R2 R0 R1",
            "POP R0",
            "RET",
            "TDOT 0 0 1",
            "NOT R0 R0",
            "AND R1 R0 R2",
            "ASSERT R1 3",
            "LDX R0 R2",
            "STX R0 R2",
            "MUL R1 R0 R0",
            "CALL 0",
        ):
            v = VM(assemble(f".overflow trap\n.word 0 2\nLI R0 100\nLI R2 -1\n{bad}"), history=10)
            v.step()
            v.step()
            before = v.state(True)
            with self.subTest(op=bad), self.assertRaises(Fault):
                v.step()
            self.assertEqual(v.state(True), before)
            self.assertEqual(len(v.history), 2)

    def test_stacks(self):
        for src in ("PUSH R1\nPUSH R2\nhalt", "CALL 0\nhalt"):
            v = VM(assemble(src), stack_limit=1)
            v.step()
            with self.assertRaises(Fault):
                v.step()
        v = run("LI R1 12\nLI R2 4\nSTX R1 R2\nLDX R0 R2\nhalt")
        self.assertEqual(v.r[0], 12)

    def test_back(self):
        p = assemble("LI R0 8\nCALL sub\nOUT R0\nHALT\nsub:PUSH R0\nST R0 0\nPOP R0\nRET")
        v = VM(p, history=20)
        trace = []
        while not v.halted:
            trace.append(v.state(True))
            v.step()
        with self.assertRaises(Fault):
            v.step()
        for expected in reversed(trace):
            self.assertTrue(v.back())
            self.assertEqual(v.state(True), expected)
        self.assertFalse(v.back())
        self.assertEqual(v.run().out, [8])

    def test_budget_and_breaks(self):
        v = VM(assemble("NOP\nJMP 0"))
        v.run(breaks={1})
        self.assertEqual(v.pc, 1)
        with self.assertRaises(Budget):
            v.run(7)
        self.assertEqual(v.steps, 8)
        with self.assertRaises(Fault):
            run("NOP")

    def test_all_logic_tables(self):
        for a, b in itertools.product(TRITS, repeat=2):
            src = f"""LI R0 {a}
            LI R1 {b}
            AND R2 R0 R1
            OR R3 R0 R1
            NOT R4 R0
            KNOWN R5 R0
            CONS R6 R0 R1
            HALT"""
            self.assertEqual(
                run(src).r[2:7], [min(a, b), max(a, b), -a, 1 if a else -1, a if a == b else 0]
            )

    def test_branches(self):
        for branch, x in [
            ("JZ R0", 0),
            ("JN R0", -1),
            ("JP R0", 1),
            ("JNZ R0", -1),
            ("BEQ", 0),
            ("BGT", 1),
            ("BLT", -1),
        ]:
            v = run(f"LI R0 {x}\nCMP R0 R1\n{branch} yes\nASSERT R1 8\nyes: HALT")
            self.assertEqual(v.steps, 4)

    def test_reset_bounds(self):
        v = VM(assemble("halt"))
        for overrides in ({0: 9842}, {243: 0}, {-1: 1}, {False: 1}, {1: 1.0}):
            with self.assertRaises(ValueError):
                v.reset(overrides)
        self.assertEqual(len(ISA), 53)


if __name__ == "__main__":
    u.main()
