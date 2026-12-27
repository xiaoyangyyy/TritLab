"""TASM 0.2: two passes, no eval, strict fields. Source-mapped instructions."""

import re
from dataclasses import dataclass

from .numeric import Format, bounds, decode

# R register, V signed value, A data address, J instruction address,
# P positive constant, F shift/fraction count, U nonnegative integer.
ISA = {
    "NOP": "",
    "HALT": "",
    "LI": "RV",
    "MOV": "RR",
    "LD": "RA",
    "ST": "RA",
    "LDX": "RR",
    "STX": "RR",
    "PUSH": "R",
    "POP": "R",
    "ADD": "RRR",
    "ADDI": "RRV",
    "SUB": "RRR",
    "MUL": "RRR",
    "DIV": "RRR",
    "MOD": "RRR",
    "NEG": "RR",
    "ABS": "RR",
    "MIN": "RRR",
    "MAX": "RRR",
    "SHL": "RRF",
    "SHR": "RRF",
    "FMUL": "RRRF",
    "CMP": "RR",
    "SIGN": "RR",
    "AND": "RRR",
    "OR": "RRR",
    "NOT": "RR",
    "KNOWN": "RR",
    "CONS": "RRR",
    "JMP": "J",
    "JZ": "RJ",
    "JN": "RJ",
    "JP": "RJ",
    "JNZ": "RJ",
    "BEQ": "J",
    "BLT": "J",
    "BGT": "J",
    "BOV": "J",
    "CLV": "",
    "CALL": "J",
    "RET": "",
    "CLR": "",
    "SETACC": "R",
    "MAC": "RR",
    "ACC": "R",
    "DOT": "AAP",
    "TDOT": "AAP",
    "BIAS": "A",
    "ACT": "RPPP",
    "ARGMAX": "RAP",
    "OUT": "R",
    "ASSERT": "RV",
}
OPS = tuple(ISA)
NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\Z")
REG = re.compile(r"R[0-8]\Z", re.I)
MAX_RAM = 1_000_000
MAX_CODE = 1_000_000


class AsmError(ValueError):
    pass


@dataclass(frozen=True)
class Instr:
    op: str
    args: tuple[int, ...]
    line: int = 0

    def __str__(self):
        parts = [f"R{v}" if k == "R" else str(v) for k, v in zip(ISA[self.op], self.args)]
        return self.op + (" " + ", ".join(parts) if parts else "")


@dataclass(frozen=True)
class Program:
    fmt: Format
    size: int
    code: tuple[Instr, ...]
    data: tuple[tuple[int, int], ...] = ()
    entry: int = 0

    def __post_init__(self):
        lo, hi = bounds(self.fmt.radix, self.fmt.width)
        if self.fmt.width not in ((3, 6, 9, 18, 27) if self.fmt.radix == 3 else (8, 16, 32, 64)):
            raise AsmError("unsupported word width")
        if type(self.size) is not int or not 1 <= self.size <= min(hi + 1, MAX_RAM):
            raise AsmError(f"RAM must have 1..{min(hi + 1, MAX_RAM)} words")
        if not 1 <= len(self.code) <= min(hi + 1, MAX_CODE):
            raise AsmError("empty program or program too long")
        if not (type(self.entry) is int and 0 <= self.entry < len(self.code)):
            raise AsmError("invalid entry")
        seen = set()
        for a, v in self.data:
            if type(a) is not int or not 0 <= a < self.size or a in seen:
                raise AsmError(f"duplicate or invalid memory address {a}")
            if type(v) is not int or not lo <= v <= hi:
                raise AsmError(f"initial value {v} out of range")
            seen.add(a)
        ranges = {
            "R": (0, 8),
            "A": (0, self.size - 1),
            "J": (0, len(self.code) - 1),
            "V": (lo, hi),
            "P": (1, hi),
            "F": (0, self.fmt.width),
            "U": (0, hi),
        }
        for ins in self.code:
            op, args = ins.op, ins.args
            if op not in ISA or len(args) != len(ISA[op]):
                raise AsmError(f"line {ins.line}: invalid {op} or operand count")
            for k, x in zip(ISA[op], args):
                a, b = ranges[k]
                if type(x) is not int or not a <= x <= b:
                    raise AsmError(f"line {ins.line}: {op} operand {x} outside [{a}, {b}]")
            if op in ("DOT", "TDOT", "ARGMAX"):
                starts = args[:2] if op != "ARGMAX" else args[1:2]
                if any(p + args[2] > self.size for p in starts):
                    raise AsmError(f"line {ins.line}: vector exceeds RAM")
            if op == "ARGMAX" and args[2] > hi + 1:
                raise AsmError(f"line {ins.line}: index exceeds word range")

    def listing(self):
        pre = [
            f".width {self.fmt.width}",
            f".ram {self.size}",
            f".overflow {self.fmt.overflow}",
            f".entry {self.entry}",
        ]
        return (
            "\n".join(pre + [f".word {a} {v}" for a, v in self.data] + [str(i) for i in self.code])
            + "\n"
        )


def literal(s, const=None):
    if const is not None and s.upper() in const:
        return const[s.upper()]
    if s[:2].lower() == "0t":
        return decode(s[2:])
    if re.fullmatch(r"[+-]?[0-9]+", s):
        return int(s)
    if re.fullmatch(r"[+-]?0[xX][0-9a-fA-F]+", s):
        return int(s, 16)
    raise AsmError(f"invalid literal or undefined symbol {s!r}")


def assemble(source, *, binary=False, overflow=None):
    code, data, labels, const, conf = [], [], {}, {}, {}
    if len(source) > 32_000_000:
        raise AsmError("source too long")
    for line, raw in enumerate(source.lstrip("\ufeff").splitlines(), 1):
        txt = re.split(r"[;#]", raw, maxsplit=1)[0].strip()
        if not txt:
            continue
        if ":" in txt:
            name, txt = txt.split(":", 1)
            name = name.upper().strip()
            if not NAME.fullmatch(name) or name in labels or name in const or REG.fullmatch(name):
                raise AsmError(f"line {line}: duplicate or invalid label {name}")
            labels[name] = len(code)
            txt = txt.strip()
            if not txt:
                continue
        if re.search(r"(^,|,\s*,|,$|^\S+\s+,)", txt):
            raise AsmError(f"line {line}: misplaced comma")
        head, *args = re.split(r"[,\s]+", txt)
        op = head.upper()
        try:
            if op == ".CONST":
                if len(args) != 2 or not NAME.fullmatch(args[0]) or REG.fullmatch(args[0]):
                    raise AsmError("expected .const NAME value")
                n = args[0].upper()
                if n in const or n in labels:
                    raise AsmError("duplicate constant")
                const[n] = literal(args[1], const)
            elif op in (".WORD", ".ARRAY"):
                if len(args) < 2 or (op == ".WORD" and len(args) != 2):
                    raise AsmError(f"wrong operands for {op}")
                base = literal(args[0], const)
                data.extend((base + i, literal(t, const)) for i, t in enumerate(args[1:]))
            elif op in (".RAM", ".WIDTH", ".ENTRY", ".OVERFLOW"):
                if len(args) != 1 or op in conf:
                    raise AsmError(f"duplicate or malformed {op}")
                conf[op] = args[0]
            elif op in ISA:
                if len(args) != len(ISA[op]):
                    raise AsmError(f"{op} expects {len(ISA[op])} operands")
                code.append((op, args, line))
            else:
                raise AsmError(f"unknown instruction {op}")
        except ValueError as e:
            raise AsmError(f"line {line}: {e}") from e

    def parse(k, s):
        if k == "R":
            if not REG.fullmatch(s):
                raise AsmError(f"invalid register {s}")
            return int(s[1])
        if k == "J" and s.upper() in labels:
            return labels[s.upper()]
        return literal(s, const)

    seq = []
    for op, args, line in code:
        try:
            seq.append(Instr(op, tuple(parse(k, s) for k, s in zip(ISA[op], args)), line))
        except ValueError as e:
            raise AsmError(f"line {line}: {e}") from e
    width = literal(conf.get(".WIDTH", "16" if binary else "9"), const)
    if binary:
        width = {3: 8, 6: 16, 9: 16, 18: 32, 27: 64}.get(width, width)
    fmt = Format(
        2 if binary else 3,
        width,
        overflow if overflow is not None else conf.get(".OVERFLOW", "wrap").lower(),
    )
    ram = literal(conf[".RAM"], const) if ".RAM" in conf else min(243, bounds(fmt.radix, width)[1] + 1)
    return Program(fmt, ram, tuple(seq), tuple(sorted(data)), parse("J", conf.get(".ENTRY", "0")))
