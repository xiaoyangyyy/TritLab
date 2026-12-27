"""Portable TLN3 inference models. No NumPy dependency on the VM or model reader."""

import struct
import zlib
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from .asm import assemble
from .numeric import nearest, pack_trits, unpack_trits

KINDS = ("fp32", "int8", "b1", "tw", "t3", "t3a3")
TERNARY = ("tw", "t3", "t3a3")
DEPLOY = ("t3", "t3a3")
INPUT_SCALE = 16
HEADER = struct.Struct("<4sBBHH")
LAYER = struct.Struct("<HH")


def activation_scale(kind):
    return 1 if kind == "t3a3" else 16


@dataclass(frozen=True)
class Layer:
    # Output-major order. Real weight = entry / divisor.
    rows: tuple
    bias: tuple
    divisor: int


@dataclass(frozen=True)
class Model:
    kind: str
    width: int
    layers: tuple[Layer, ...]

    def __post_init__(self):
        if self.kind not in KINDS or type(self.width) is not int or not 1 <= self.width <= 4096:
            raise ValueError("invalid network header")
        if not 1 <= len(self.layers) <= 16:
            raise ValueError("invalid network depth")
        fan = self.width
        for layer in self.layers:
            if (
                type(layer.divisor) is not int
                or not 1 <= layer.divisor <= 65535
                or not 1 <= len(layer.rows) <= 4096
                or len(layer.rows) != len(layer.bias)
                or self.kind == "fp32"
                and layer.divisor != 1
            ):
                raise ValueError("invalid layer")
            if self.kind in DEPLOY:
                if not all(type(b) is int and -32768 <= b <= 32767 for b in layer.bias):
                    raise ValueError("expected integer biases")
            elif not all(isfinite(b) for b in layer.bias):
                raise ValueError("nonfinite bias")
            for row in layer.rows:
                if len(row) != fan:
                    raise ValueError("wrong input dimension")
                if self.kind == "fp32":
                    valid = all(isfinite(v) for v in row)
                elif self.kind == "int8":
                    valid = all(type(v) is int and -127 <= v <= 127 for v in row)
                else:
                    choices = (-1, 1) if self.kind == "b1" else (-1, 0, 1)
                    valid = all(type(v) is int and v in choices for v in row)
                if not valid:
                    raise ValueError("invalid weight")
            fan = len(layer.rows)

    @property
    def dims(self):
        return (self.width,) + tuple(len(layer.rows) for layer in self.layers)

    def integer_trace(self, pixels):
        """Reference path for all-integer deployed models, before logit scaling."""
        if self.kind not in DEPLOY:
            raise ValueError("integer inference requires t3 or t3a3")
        if len(pixels) != self.width or any(type(p) is not int or not 0 <= p <= 16 for p in pixels):
            raise ValueError("expected integer input features in [0,16]")
        x = pixels
        q, cap = INPUT_SCALE, activation_scale(self.kind)
        outputs = []
        for i, layer in enumerate(self.layers):
            z = [b + sum(p * w for p, w in zip(x, row)) for row, b in zip(layer.rows, layer.bias)]
            if i + 1 != len(self.layers):
                z = [max(-cap, min(cap, nearest(v * cap, q * layer.divisor))) for v in z]
            x = z
            q = cap
            outputs.append(z)
        return outputs

    def predict(self, pixels):
        z = self.integer_trace(pixels)[-1]
        return z.index(max(z))

    def dumps(self):
        body = bytearray(
            HEADER.pack(b"TLN3", KINDS.index(self.kind), len(self.layers), self.width, INPUT_SCALE)
        )
        for layer in self.layers:
            body.extend(LAYER.pack(len(layer.rows), layer.divisor))
            w = [x for row in layer.rows for x in row]
            if self.kind in TERNARY:
                body.extend(pack_trits(w))
            elif self.kind == "b1":
                body.extend(
                    bytes(
                        sum(int(v > 0) << j for j, v in enumerate(w[i : i + 8]))
                        for i in range(0, len(w), 8)
                    )
                )
            else:
                body.extend(struct.pack(f"<{len(w)}" + ("f" if self.kind == "fp32" else "b"), *w))
            body.extend(
                struct.pack(f"<{len(layer.bias)}" + ("h" if self.kind in DEPLOY else "f"), *layer.bias)
            )
        body.extend(struct.pack("<I", zlib.crc32(body)))
        return bytes(body)

    @classmethod
    def loads(cls, buf):
        if not HEADER.size + 4 <= len(buf) <= 64_000_000:
            raise ValueError("invalid model size")
        if zlib.crc32(buf[:-4]) != struct.unpack("<I", buf[-4:])[0]:
            raise ValueError("model checksum mismatch")
        magic, k, n, fan, scale = HEADER.unpack_from(buf)
        if (
            magic != b"TLN3"
            or scale != INPUT_SCALE
            or not 1 <= n <= 16
            or not 1 <= fan <= 4096
            or k >= len(KINDS)
        ):
            raise ValueError("bad model header")
        pos = HEADER.size

        def take(count):
            nonlocal pos
            if pos + count > len(buf) - 4:
                raise ValueError("truncated model")
            pos += count
            return buf[pos - count : pos]

        kind, first = KINDS[k], fan
        layers = []
        count = 0
        for _ in range(n):
            out, d = LAYER.unpack(take(LAYER.size))
            if not 1 <= out <= 4096 or not d:
                raise ValueError("bad layer header")
            length = fan * out
            count += length
            if count > 4_000_000:
                raise ValueError("network too large")
            if kind in TERNARY:
                weights = unpack_trits(take((length + 4) // 5), length)
            elif kind == "b1":
                raw = take((length + 7) // 8)
                if length % 8 and raw[-1] >> (length % 8):
                    raise ValueError("bad bit padding")
                weights = tuple(1 if raw[i // 8] & (1 << (i % 8)) else -1 for i in range(length))
            elif kind == "int8":
                weights = struct.unpack(f"<{length}b", take(length))
            else:
                weights = struct.unpack(f"<{length}f", take(4 * length))
            if kind in DEPLOY:
                bias = struct.unpack(f"<{out}h", take(2 * out))
            else:
                bias = struct.unpack(f"<{out}f", take(4 * out))
            layers.append(Layer(tuple(weights[i : i + fan] for i in range(0, length, fan)), bias, d))
            fan = out
        if pos != len(buf) - 4:
            raise ValueError("unexpected model trailer")
        return cls(kind, first, tuple(layers))

    @classmethod
    def read(cls, path):
        return cls.loads(Path(path).read_bytes())


@dataclass(frozen=True)
class Deployment:
    source: str
    regions: tuple[tuple[int, int], ...]  # layer output (address, length)
    words: int

    def program(self, binary=False):
        return assemble(self.source, binary=binary)


def compile_model(model, pixels=None):
    """Lower a quantized MLP to ordinary TASM, with no model-specific VM hooks."""
    if model.kind not in DEPLOY:
        raise ValueError("VM export requires integer activations (t3 or t3a3)")
    pixels = [0] * model.width if pixels is None else list(pixels)
    model.integer_trace(pixels)  # shape/range contract
    write = model.width
    regions = []
    init = [".array 0 " + " ".join(map(str, pixels))]
    ops = []
    base, fan, q, cap = 0, model.width, INPUT_SCALE, activation_scale(model.kind)
    max_value = max(model.width, 16)
    for i, layer in enumerate(model.layers):
        n = len(layer.rows)
        weights = write
        bias = weights + n * fan
        dest = bias + n
        write = dest + n
        regions.append((dest, n))
        max_value = max(max_value, q * layer.divisor, max(abs(x) for x in layer.bias) + fan * q)
        init.append(f"; Layer {i + 1} ({fan} -> {n})")
        init.extend(
            f".array {weights + j * fan} " + " ".join(map(str, row)) for j, row in enumerate(layer.rows)
        )
        init.append(f".array {bias} " + " ".join(map(str, layer.bias)))
        ops.append(f"; Layer {i + 1}, outputs M[{dest}..{dest + n - 1}]")
        for j in range(n):
            ops.extend(
                [
                    f"TDOT {base}, {weights + j * fan}, {fan}",
                    f"BIAS {bias + j}",
                    f"ACT R0, {cap}, {q * layer.divisor}, {cap}"
                    if i + 1 < len(model.layers)
                    else "ACC R0",
                    f"ST R0, {dest + j}",
                ]
            )
        base, fan, q = dest, n, cap
    ops.extend([f"ARGMAX R1, {base}, {fan}", "OUT R1", "HALT"])
    width = 9 if max(write - 1, max_value, len(ops) - 1) <= 9841 else 18
    text = "\n".join([f".width {width}", f".ram {write}", ".overflow trap", *init, *ops]) + "\n"
    return Deployment(text, tuple(regions), write)
