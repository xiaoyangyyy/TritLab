"""TDL1 interoperability. Real packing includes header, scales and unquantized tensors.
A fixed-size slot contains one complete TDL1 file followed only by zero padding."""

import hashlib
import math
import mmap
import os
import shutil
import struct
import tempfile
import zlib
from pathlib import Path

import numpy as np

from spec import DISK, HEADER, KIND, QUANT, ROOT, disk_bytes, matrix, parts

POW = np.array([1, 3, 9, 27, 81], dtype=np.uint16)
TABLE = ((np.arange(243, dtype=np.uint16)[:, None] // POW) % 3).astype(np.int8) - 1
BYMODE = {v: k for k, v in DISK.items()}


def pack(q, mode):
    q = np.asarray(q, dtype=np.int8).reshape(-1)
    if mode == "INT8":
        if (q == -128).any():
            raise ValueError("INT8 out of range")
        return q.tobytes()
    if mode == "INT4":
        if q.size % 2 or q.min() < -7 or q.max() > 7:
            raise ValueError("INT4 out of range")
        v = (q + 7).astype(np.uint8)
        return (v[::2] | (v[1::2] << 4)).tobytes()
    if mode != "T3" or q.min() < -1 or q.max() > 1:
        raise ValueError("invalid trits")
    v = (q + 1).astype(np.uint8)
    if v.size % 5:
        v = np.pad(v, (0, -v.size % 5))
    v = v.reshape(-1, 5)
    # Unsigned 8-bit intermediate sums never exceed 242.
    return (v[:, 0] + 3 * v[:, 1] + 9 * v[:, 2] + 27 * v[:, 3] + 81 * v[:, 4]).tobytes()


def unpack(raw, n, mode):
    u = np.frombuffer(raw, np.uint8)
    if mode == "INT8":
        if len(u) != n or (u == 128).any():
            raise ValueError("illegal INT8")
        return u.view(np.int8)
    if mode == "INT4":
        if len(u) * 2 != n or (u & 15).max() > 14 or (u >> 4).max() > 14:
            raise ValueError("illegal INT4")
        q = np.empty(n, np.int8)
        q[::2] = u & 15
        q[1::2] = u >> 4
        return q - 7
    if mode != "T3" or len(u) != (n + 4) // 5 or (u >= 243).any() or (n % 5 and u[-1] >= 3 ** (n % 5)):
        raise ValueError("illegal T3 stream")
    return TABLE[u].reshape(-1)[:n]


def map_checkpoint(n, folder=ROOT / "build"):
    """Keep a large export in a local temporary file in low-commit environments."""
    return (
        os.environ.get("TRITLAB_MAPPED_WEIGHTS") == "1"
        and n >= 96 << 20
        and folder.is_dir()
        and shutil.disk_usage(folder).free > n + (680 << 20)
    )


def checkpoint_buffer(n, mapped, folder=ROOT / "build"):
    if not mapped:
        return bytearray(n)
    with tempfile.TemporaryFile(dir=folder, prefix="tdl-") as f:
        f.truncate(n)
        return mmap.mmap(f.fileno(), n, access=mmap.ACCESS_WRITE)


def blob_from_training(model, reuse=None):
    """Export the current master. Reuse existing terminal scratch buffers for scales/codes."""
    d = model.d
    mode = model.mode
    total = disk_bytes(d, mode)
    if reuse is not None and len(reuse) != total:
        raise ValueError("checkpoint reuse size")
    data = reuse if reuse is not None else checkpoint_buffer(total, map_checkpoint(total))
    target = memoryview(data)
    at = HEADER.size
    zeros = 0

    def push(buf):
        nonlocal at
        v = memoryview(buf).cast("B")
        target[at : at + len(v)] = v
        at += len(v)

    for name, shape, _off in parts(d):
        w = model.master[name]
        n = math.prod(shape)
        if mode in QUANT and matrix(name):
            # Captured graphs are idle. Reuse the gradient and reduction space.
            codebuf = model.grad[name]
            scbuf = model.a
            if scbuf.n < 4 * shape[0]:
                raise ValueError("not enough scale scratch")
            model.gpu.call("quant", w, None, scbuf, codebuf, *shape, KIND[mode])
            scales = scbuf.get(shape[0])
            q = codebuf.get(n, np.int8)
            zeros += n - int(np.count_nonzero(q))
            push(scales)
            push(pack(q, mode))
        elif mode == "FP16":
            model.gpu.call("convert", w, model.grad[name], n, 16)
            push(model.grad[name].get(n, np.float16))
        else:
            push(w.get(n))
    if at != total or len(data) != total:
        raise ValueError("output size")
    HEADER.pack_into(data, 0, b"TDL1", b"gpt", DISK[mode].encode(), d, total - HEADER.size, 0)
    crc = zlib.crc32(memoryview(data)[HEADER.size :], zlib.crc32(data[:20]))
    struct.pack_into("<I", data, 20, crc)
    return data, zeros


def parse(data, slot=False):
    v = memoryview(data).cast("B")
    if len(v) < HEADER.size:
        raise ValueError("short stream")
    mg, arch, raw, d, n, crc = HEADER.unpack_from(v)
    mode = BYMODE.get(raw.rstrip(b"\0").decode("ascii"))
    end = n + HEADER.size
    if (
        mg != b"TDL1"
        or arch != b"gpt\0"
        or mode is None
        or not (8 <= d <= 4096)
        or d % 8
        or end != disk_bytes(d, mode)
        or end > len(v)
        or (end != len(v) and not slot)
        or (slot and any(v[end:]))
        or crc != zlib.crc32(v[24:end], zlib.crc32(v[:20]))
    ):
        raise ValueError("invalid header, payload length, padding or CRC32")
    return d, mode, end


def fields(data, slot=False):
    d, mode, end = parse(data, slot)
    cur = HEADER.size
    buf = memoryview(data).cast("B")

    def read(n, kind):
        nonlocal cur
        a = np.frombuffer(buf, kind, n, cur)
        cur += a.nbytes
        return a

    for name, shape, _off in parts(d):
        n = math.prod(shape)
        if mode in QUANT and matrix(name):
            sc = read(shape[0], "<f4")
            if not np.isfinite(sc).all() or sc.min() < 0:
                raise ValueError("invalid scale")
            per = {"T3": 5, "INT4": 2, "INT8": 1}[mode]
            code = read((n + per - 1) // per, "u1")
            if mode == "T3":
                if code.max() > 242 or (n % 5 and code[-1] >= 3 ** (n % 5)):
                    raise ValueError("trits")
            if mode == "INT4" and ((code & 15).max() == 15 or (code >> 4).max() == 15):
                raise ValueError("nibbles")
            if mode == "INT8" and (code == 128).any():
                raise ValueError("int8")
            yield name, shape, code, sc
        else:
            a = read(n, "<f2" if mode == "FP16" else "<f4")
            if not np.isfinite(a).all():
                raise ValueError("invalid float")
            yield name, shape, a, None
    if cur != end:
        raise ValueError("bad payload")


def dense(data, slot=False):
    d, mode, _ = parse(data, slot)
    for key, shape, value, scale in fields(data, slot):
        if scale is None:
            yield key, value.reshape(shape).astype(np.float32)
        else:
            q = unpack(value, math.prod(shape), mode)
            yield key, q.reshape(shape) * scale[:, None]


def slot_bytes(data, cap):
    d, mode, n = parse(data)
    if not n <= cap < disk_bytes(d + 8, mode):
        raise ValueError("expected maximal width at cap")
    return bytes(data) + bytes(cap - n)


def slot_digest(data, cap):
    d, mode, n = parse(data)
    if cap < n:
        raise ValueError("model exceeds budget")
    h = hashlib.sha256(data)
    h.update(bytes(cap - n))
    return h.hexdigest()


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--slot", type=int)
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    payload = args.model.read_bytes()
    d, m, n = parse(payload, slot=True)
    list(fields(payload, slot=True))
    print(m, d, n, "bytes in slot", len(payload))
    if args.slot:
        dest = args.save or args.model.with_suffix(".slot")
        if dest.resolve() == args.model.resolve():
            raise ValueError("refusing to overwrite source")
        dest.write_bytes(slot_bytes(payload[:n], args.slot))
        print(dest, args.slot, slot_digest(payload[:n], args.slot))


if __name__ == "__main__":
    main()
