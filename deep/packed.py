"""TDL1 stores every tensor needed for inference. No optimizer, graph data or code."""

import struct
import zlib
from pathlib import Path

import numpy as np
import torch

from nets import DEFAULTS, SUPPORTED, Conv, Linear, create, quantize

HEADER = struct.Struct("<4s4s4sIII")
POW = 3 ** np.arange(5, dtype=np.int16)
TABLE = ((np.arange(243)[:, None] // POW) % 3 - 1).astype(np.int8)


def pack_ternary(q):
    q = np.asarray(q).ravel()
    if not np.isin(q, [-1, 0, 1]).all():
        raise ValueError("illegal trit")
    q = np.pad(q.astype(np.int16) + 1, (0, -q.size % 5)).reshape(-1, 5)
    return (q @ POW).astype("u1").tobytes()


def unpack_ternary(buf, n):
    a = np.frombuffer(buf, "u1")
    if len(a) != (n + 4) // 5 or np.any(a >= 243):
        raise ValueError("bad ternary stream")
    if n % 5 and a[-1] >= 3 ** (n % 5):
        raise ValueError("nonzero pad digits")
    return TABLE[a].ravel()[:n]


def targets(net):
    return {name + ".weight" for name, m in net.named_modules() if isinstance(m, (Linear, Conv))}


def fields(net):
    return [(k, v) for k, v in net.state_dict().items() if not k.endswith("num_batches_tracked")]


def encode(net, arch, width, mode):
    if mode not in (*SUPPORTED, "FP16"):
        raise ValueError(mode)
    width = width or DEFAULTS[arch]
    binary = bytearray()
    layers = targets(net)
    quantized = 0
    zeros = 0
    total = 0
    for key, w in fields(net):
        total += w.numel()
        if key not in layers or mode in ("FP16", "FP32"):
            binary.extend(w.cpu().numpy().astype("<f2" if mode == "FP16" else "<f4").tobytes())
            continue
        q, scale = quantize(w, mode)
        q = q.cpu().numpy().astype("i1").ravel()
        binary.extend(scale.cpu().numpy().astype("<f4").tobytes())
        quantized += q.size
        zeros += int((q == 0).sum())
        if mode == "B1":
            binary.extend(np.packbits(q > 0, bitorder="little").tobytes())
        elif mode == "T3":
            binary.extend(pack_ternary(q))
        elif mode == "W4":
            codes = np.pad((q + 7).astype("u1"), (0, q.size % 2))
            binary.extend((codes[::2] | (codes[1::2] << 4)).tobytes())
        else:
            binary.extend(q.tobytes())
    head = HEADER.pack(b"TDL1", arch.encode(), mode.encode(), width, len(binary), 0)
    head = head[:-4] + struct.pack("<I", zlib.crc32(head[:-4] + binary))
    return bytes(head + binary), dict(
        floats=total - quantized, quantized=quantized, zeros=zeros, bytes=len(head + binary)
    )


def decode(buf):
    if len(buf) < HEADER.size:
        raise ValueError("truncated header")
    magic, arch, mode, width, n, crc = HEADER.unpack_from(buf)
    arch = arch.rstrip(b"\0").decode("ascii")
    mode = mode.rstrip(b"\0").decode("ascii")
    payload = buf[HEADER.size :]
    if (
        magic != b"TDL1"
        or n != len(payload)
        or crc != zlib.crc32(buf[: HEADER.size - 4] + payload)
        or mode not in (*SUPPORTED, "FP16")
        or arch not in DEFAULTS
        or not 1 <= width <= 512
    ):
        raise ValueError("bad TDL1 header or checksum")
    with torch.random.fork_rng(devices=[]):
        net = create(arch, "FP32", width).eval()
    layers = targets(net)
    cur = 0

    def read(n, kind):
        nonlocal cur
        a = np.frombuffer(payload, kind, count=n, offset=cur)
        cur += a.nbytes
        return a

    for key, w in fields(net):
        n = w.numel()
        if key not in layers or mode in ("FP32", "FP16"):
            x = read(n, "<f2" if mode == "FP16" else "<f4").astype(np.float32)
        else:
            scale = read(len(w), "<f4")
            if mode == "T3":
                q = unpack_ternary(read((n + 4) // 5, "u1"), n)
            elif mode == "W4":
                codes = read((n + 1) // 2, "u1")
                raw = np.stack([codes & 15, codes >> 4], axis=1).ravel()
                if (raw == 15).any() or (n % 2 and raw[-1] != 0):
                    raise ValueError("bad W4 data")
                q = raw[:n].astype("i1") - 7
            elif mode == "B1":
                q = (
                    np.unpackbits(read((n + 7) // 8, "u1"), count=n, bitorder="little").astype("i1") * 2
                    - 1
                )
            else:
                q = read(n, "i1")
            x = q.reshape(len(w), -1) * scale[:, None]
        if not np.isfinite(x).all():
            raise ValueError("nonfinite tensor")
        w.copy_(torch.from_numpy(x.reshape(w.shape)))
    if cur != len(payload):
        raise ValueError("extra bytes")
    return net, arch, mode, width


def load(path):
    return decode(Path(path).read_bytes())[0]
