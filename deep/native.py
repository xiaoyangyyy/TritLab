"""AVX2 CPU decoder: compile from the bundled source, transcode once, then run."""

import argparse
import ctypes as ct
import json
import os
import platform
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = ct.c_void_p


class Mat(ct.Structure):
    _fields_ = [("ptr", P), ("gain", P)]


class Layer(ct.Structure):
    _fields_ = [
        ("g1", P),
        ("b1", P),
        ("g2", P),
        ("b2", P),
        ("qkv", Mat),
        ("proj", Mat),
        ("up", Mat),
        ("down", Mat),
    ]


class Model(ct.Structure):
    _fields_ = [("pos", P), ("tok", P), ("g", P), ("b", P), ("block", Layer * 3)]


MODES = ["FP32", "FP16", "W8", "T3", "B1", "T3A8", "REF8", "W4"]


def cpu_check():
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as flags
    except ImportError:
        from numpy.core._multiarray_umath import __cpu_features__ as flags
    required = {"AVX2", "F16C", "FMA3"}
    if not all(flags.get(k, False) for k in required):
        raise RuntimeError("The optional CPU decoder requires AVX2, F16C and FMA3.")


def build():
    cpu_check()
    out = HERE / "build"
    out.mkdir(exist_ok=True)
    src = HERE / "decoder.cpp"
    if os.name == "nt":
        vswhere = (
            Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        )
        vs = subprocess.check_output(
            [
                vswhere,
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            text=True,
        ).strip()
        env = Path(vs) / "VC/Auxiliary/Build/vcvars64.bat"
        if not env.is_file():
            raise FileNotFoundError("Visual Studio C++ tools required")
        cmd = f'call "{env}" >nul && cl /nologo /EHsc /O2 /fp:precise /arch:AVX2 /std:c++17 /LD ..\\decoder.cpp /Fe:decoder.dll'
        subprocess.run('cmd.exe /d /s /c "' + cmd + '"', cwd=out, check=True)
        return out / "decoder.dll"
    dest = out / "decoder.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-mavx2",
            "-mf16c",
            "-mfma",
            "-shared",
            "-fPIC",
            str(src),
            "-o",
            str(dest),
        ],
        check=True,
    )
    return dest


def library(rebuild=False):
    cpu_check()
    dll = HERE / "build" / ("decoder.dll" if os.name == "nt" else "decoder.so")
    if rebuild or not dll.exists() or dll.stat().st_mtime < (HERE / "decoder.cpp").stat().st_mtime:
        dll = build()
    lib = ct.CDLL(str(dll))
    lib.decoder.argtypes = [ct.POINTER(Model), ct.c_int, P, ct.c_int, P]
    lib.decoder.restype = ct.c_int
    return lib


class Decoder:
    def __init__(self, lib, path, mode=None):
        self.lib = lib
        buf = Path(path).read_bytes()
        magic, arch, fmt, d, n, crc = struct.unpack_from("<4s4s4sIII", buf)
        fmt = fmt.rstrip(b"\0").decode()
        if (
            magic != b"TDL1"
            or arch != b"gpt\0"
            or d != 96
            or len(buf) != 24 + n
            or crc != zlib.crc32(buf[:20] + buf[24:])
            or fmt not in MODES[:5] + ["W4"]
        ):
            raise ValueError("Expected a valid GPT width 96 TDL1 file")
        mode = mode or fmt
        if mode not in {fmt, "FP32"} and not (fmt == "T3" and mode in ("T3A8", "REF8")):
            raise ValueError("unsupported kernel")
        self.mode = mode
        self.arr = []
        cursor = 24

        def read(n, kind):
            nonlocal cursor
            x = np.frombuffer(buf, kind, count=n, offset=cursor)
            cursor += x.nbytes
            return x

        def store(x):
            a = np.array(x, order="C", copy=True)
            if not np.isfinite(a).all():
                raise ValueError("non-finite weights")
            self.arr.append(a)
            return a.ctypes.data

        def floating(n):
            return store(read(n, "<f2" if fmt == "FP16" else "<f4").astype("f4"))

        def matrix(h, w):
            n = h * w
            if fmt in ("FP32", "FP16"):
                data = read(n, "<f2" if fmt == "FP16" else "<f4")
                return Mat(store(data.astype("f4") if mode == "FP32" else data), None)
            gain = read(h, "<f4")
            if fmt == "W8":
                q = read(n, "i1")
            elif fmt == "W4":
                nibbles = read((n + 1) // 2, "u1")
                q = np.stack([nibbles & 15, nibbles >> 4], 1).ravel()[:n].astype("i1") - 7
                if np.any(q > 7):
                    raise ValueError("bad W4 code")
            elif fmt == "T3":
                q5 = read((n + 4) // 5, "u1")
                if np.any(q5 >= 243):
                    raise ValueError("invalid 5-trit group")
                q = (
                    np.stack([(q5 // a) % 3 for a in (1, 3, 9, 27, 81)], axis=1)
                    .ravel()[:n]
                    .astype("i1")
                    - 1
                )
            else:
                bits = read((n + 7) // 8, "u1")
                q = np.unpackbits(bits, bitorder="little", count=n).astype("i1") * 2 - 1
            if mode == "FP32":
                return Mat(store(q.reshape(h, w) * gain[:, None]), None)
            if mode in ("T3", "T3A8"):
                a = (q + 1).astype("u1").reshape(-1, 4, 8)
                packed = a[:, 0] | (a[:, 1] << 2) | (a[:, 2] << 4) | (a[:, 3] << 6)
            elif mode == "B1":
                packed = bits
            elif mode == "W4":
                packed = nibbles
            else:
                packed = q
            return Mat(store(packed), store(gain))

        self.obj = Model()
        self.obj.pos = floating(64 * d)
        self.obj.tok = floating(65 * d)
        for b in self.obj.block:
            b.g1 = floating(d)
            b.b1 = floating(d)
            b.qkv = matrix(3 * d, d)
            b.proj = matrix(d, d)
            b.g2 = floating(d)
            b.b2 = floating(d)
            b.up = matrix(4 * d, d)
            b.down = matrix(d, 4 * d)
        self.obj.g = floating(d)
        self.obj.b = floating(d)
        if cursor != len(buf):
            raise ValueError("bad payload length")
        self.resident = sum(a.nbytes for a in self.arr)
        self.index = MODES.index(mode)

    def __call__(self, tokens, out=None):
        if (
            not isinstance(tokens, np.ndarray)
            or tokens.dtype != np.uint8
            or not tokens.flags.c_contiguous
        ):
            raise TypeError("tokens must be a contiguous uint8 array")
        if not 1 <= tokens.size <= 1000000:
            raise ValueError("bad token count")
        if out is None:
            out = np.empty((tokens.size, 65), np.float32)
        if (
            out.shape != (tokens.size, 65)
            or out.dtype != np.float32
            or not out.flags.c_contiguous
            or not out.flags.writeable
            or np.shares_memory(tokens, out)
        ):
            raise ValueError("invalid output")
        code = self.lib.decoder(
            ct.byref(self.obj), self.index, tokens.ctypes.data, tokens.size, out.ctypes.data
        )
        if code:
            raise ValueError("decoder rejected input " + str(code))
        return out


def main():
    from datasets import text_data

    p = argparse.ArgumentParser()
    p.add_argument("--file", default="results/gpt-96-2400/101-T3/T3.tdl")
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--context", default="The king")
    p.add_argument("--build", action="store_true")
    args = p.parse_args()
    lib = library(args.build)
    g = Decoder(lib, args.file, args.mode)
    vocab = text_data()[-1]
    if not args.context or len(args.context) > 64 or set(args.context) - set(vocab):
        raise ValueError("Use 1..64 characters from " + repr(vocab))
    inp = np.array([vocab.index(c) for c in args.context], np.uint8)
    z = g(inp)[-1]
    prob = np.exp(z - z.max())
    prob /= prob.sum()
    print(
        json.dumps(
            dict(
                cpu=platform.processor(),
                mode=g.mode,
                weights_bytes=g.resident,
                next_char={vocab[i]: round(float(prob[i]), 5) for i in prob.argsort()[-5:][::-1]},
            )
        )
    )


if __name__ == "__main__":
    main()
