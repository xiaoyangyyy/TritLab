"""TR02 file: little-endian envelope and canonical packed trit instruction/data stream."""

import struct
import zlib

from .asm import ISA, MAX_CODE, MAX_RAM, OPS, Instr, Program
from .numeric import Format, digits, number, pack_trits

HEADER = struct.Struct("<4sBBIIII")
POLICIES = ("wrap", "sat", "trap")


def dumps(p):
    if p.fmt.radix != 3:
        raise ValueError("TR02 only encodes ternary programs")
    w = p.fmt.width

    def stream():
        for ins in p.code:
            yield from digits(OPS.index(ins.op) - 40, 4)
            for k, v in zip(ISA[ins.op], ins.args):
                yield from digits(v - 4, 2) if k == "R" else digits(v, w)
        for a, v in p.data:
            yield from digits(a, w)
            yield from digits(v, w)

    head = HEADER.pack(
        b"TR02", w, POLICIES.index(p.fmt.overflow), p.size, p.entry, len(p.code), len(p.data)
    )
    blob = head + pack_trits(stream())
    return blob + struct.pack("<I", zlib.crc32(blob))


def loads(blob):
    if not HEADER.size + 4 <= len(blob) <= 40_000_000:
        raise ValueError("invalid ROM size")
    if zlib.crc32(blob[:-4]) != struct.unpack("<I", blob[-4:])[0]:
        raise ValueError("ROM checksum mismatch")
    magic, w, mode, size, entry, n, d = HEADER.unpack_from(blob)
    if (
        magic != b"TR02"
        or w not in (3, 6, 9, 18, 27)
        or mode >= len(POLICIES)
        or n > MAX_CODE
        or size > MAX_RAM
        or d > size
    ):
        raise ValueError("bad ROM header")
    buf = memoryview(blob)[HEADER.size : -4]
    index = 0

    def field(length):
        nonlocal index
        if index + length > len(buf) * 5:
            raise ValueError("truncated ROM")
        ds = []
        for i in range(index, index + length):
            v = buf[i // 5]
            if v >= 243:
                raise ValueError("invalid packed byte")
            ds.append(v // (3 ** (i % 5)) % 3 - 1)
        index += length
        return number(ds)

    seq = []
    for _ in range(n):
        op = field(4) + 40
        if op >= len(OPS):
            raise ValueError("reserved opcode")
        op = OPS[op]
        args = tuple(field(2) + 4 if k == "R" else field(w) for k in ISA[op])
        seq.append(Instr(op, args))
    data = tuple((field(w), field(w)) for _ in range(d))
    if (index + 4) // 5 != len(buf) or index % 5 and buf[-1] >= 3 ** (index % 5):
        raise ValueError("invalid trailing data")
    return Program(Format(3, w, POLICIES[mode]), size, tuple(seq), data, entry)
