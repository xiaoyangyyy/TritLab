"""CPU timing protocol. Validate before timing. Independent data and ALU workloads."""

import ctypes as ct
import gc
import os
import platform
import random
import statistics as st
import subprocess
import sys
import tempfile
import tracemalloc
import warnings
from pathlib import Path
from time import perf_counter_ns, sleep

import numpy as np

from .asm import assemble
from .network import DEPLOY, KINDS, Model, activation_scale
from .numeric import pack_trits, unpack_trits
from .research import host, save
from .train import ROOT, SHAPES, Kernel, load_split
from .vm import VM


def measure(tasks, *, units=1, rounds=31, warmups=3, target_ms=12):
    """Randomized blocked rounds. Summary in microseconds per unit."""
    repeats = {}
    rng = random.Random(931)
    for name, task in tasks.items():
        for _ in range(warmups):
            task()
        n = 1
        while True:
            start = perf_counter_ns()
            for _ in range(n):
                task()
            elapsed = perf_counter_ns() - start
            if elapsed >= target_ms * 1e6 / 3 or n > 100000:
                break
            n *= 2
        repeats[name] = max(1, round(n * target_ms * 1e6 / max(1, elapsed)))
    names = list(tasks)
    values = {k: [] for k in tasks}
    active = gc.isenabled()
    gc.disable()
    try:
        for _ in range(rounds):
            rng.shuffle(names)
            for name in names:
                task, n = tasks[name], repeats[name]
                start = perf_counter_ns()
                for _ in range(n):
                    task()
                values[name].append((perf_counter_ns() - start) / 1000 / n / units)
    finally:
        if active:
            gc.enable()
    return {
        k: dict(
            median_us=st.median(v),
            p10_us=float(np.quantile(v, 0.1)),
            p90_us=float(np.quantile(v, 0.9)),
            repeats=repeats[k],
            raw_us=v,
        )
        for k, v in values.items()
    }


def peak_work(kernel, x):
    """Median peak of traced allocations within a hot forward pass."""
    kernel(x)
    peaks = []
    for _ in range(5):
        tracemalloc.start()
        try:
            result = kernel(x)
            peaks.append(tracemalloc.get_traced_memory()[1])
            del result
        finally:
            tracemalloc.stop()
    return st.median(peaks)


def python_speed():
    # No overflow in the loop for any machine. All models have identical control flow.
    loop = """LI R0, 243
    LI R1, 3
    LI R2, 0
    loop: ADD R2, R2, R1
          ADDI R0, R0, -1
          JNZ R0, loop
    OUT R2
    HALT"""
    machines = {
        k: VM(assemble(loop, binary=k == "int16"), exact=k == "exact")
        for k in ("int16", "fast", "exact")
    }
    machines["exact"] = VM(assemble(loop), exact=True, packed=False)
    for v in machines.values():
        if v.run().out != [729] or v.sticky:
            raise AssertionError(v.state())
    steps = machines["fast"].steps
    vc = measure({k: lambda v=v: v.reset().run() for k, v in machines.items()}, units=steps)
    x, y = load_split("tes")
    kernels = {k: Kernel(Model.read(ROOT / "models" / f"{k}.tln")) for k in KINDS}
    batch = measure({k: lambda fn=fn: fn(x) for k, fn in kernels.items()}, units=len(y))
    one = measure({k: lambda fn=fn: fn(x[:1]) for k, fn in kernels.items()})
    memory = {}
    for k, fn in kernels.items():
        memory[k] = sum(u.nbytes + b.nbytes for u, b, d in fn.params)
    work = {k: dict(single=peak_work(fn, x[:1]), batch=peak_work(fn, x)) for k, fn in kernels.items()}
    return dict(
        vm_us_step=vc,
        loop_steps=steps,
        numpy_batch_us_sample=batch,
        peak_work_bytes=work,
        numpy_single_us=one,
        numpy_parameter_bytes=memory,
    )


def build_native(temp):
    src = ROOT / "native/kernels.cpp"
    if platform.machine().lower() not in ("amd64", "x86_64"):
        raise RuntimeError("native comparison requires x86-64 AVX2")
    feats = getattr(getattr(np, "_core", None), "_multiarray_umath", None)
    if feats is None:
        from numpy.core import _multiarray_umath as feats
    if not feats.__cpu_features__.get("AVX2", False):
        raise RuntimeError("AVX2 not available")
    if sys.platform == "win32":
        out = temp / "kernels.dll"
        flags = "/std:c++17 /arch:AVX2 /fp:precise /O2 /LD /EHsc /nologo"
        import shutil

        if shutil.which("cl"):
            builder = ["cl", *flags.split(), str(src), "/Fe:" + str(out)]
        else:
            finder = (
                Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
                / "Microsoft Visual Studio/Installer/vswhere.exe"
            )
            vs = subprocess.check_output(
                [
                    str(finder),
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
                raise RuntimeError("MSVC x64 build tools missing")
            script = temp / "build.cmd"
            script.write_text(
                f'@call "{env}" >nul\n@if errorlevel 1 exit /b 1\ncl {flags} kernels.cpp /Fe:kernels.dll\n'
            )
            shutil.copyfile(src, temp / "kernels.cpp")
            builder = ["cmd.exe", "/d", "/c", "build.cmd"]
    else:
        out = temp / "kernels.so"
        flags = "-std=c++17 -mavx2 -O3 -fPIC -shared -ffp-contract=off"
        builder = ["c++", *flags.split(), str(src), "-o", str(out)]
    subprocess.run(builder, cwd=temp, check=True)
    return ct.CDLL(str(out)), flags


def native_calls(lib, kind, variant, x):
    m = Model.read(ROOT / "models" / f"{kind}.tln")
    if m.dims != SHAPES:
        raise ValueError("AVX2 kernel is specialized to 64x64x32x10")
    if not x.flags.c_contiguous or x.dtype != np.uint8 or x.shape[1] != 64 or x.max() > 16:
        raise ValueError("invalid fixed kernel input")
    if variant not in (("i8", "i16", "sign", "packed") if kind in DEPLOY else ("fp",)):
        raise ValueError("incompatible model and kernel")
    func = getattr(lib, "infer_" + variant)
    ptr = ct.c_void_p
    c = ct.c_int
    func.restype = None
    if kind not in DEPLOY:
        func.argtypes = [ptr, c, ptr, ptr, ptr]
        w = np.concatenate(
            [(np.array(layer.rows, "f") / layer.divisor).flatten() for layer in m.layers]
        )
        b = np.concatenate([np.array(layer.bias, "f") for layer in m.layers])
        extra = ()
        y = np.empty((len(x), 10), dtype="f")
        expected = Kernel(m)(x)
    else:
        func.argtypes = [ptr, c, ptr, ptr, c, c, c, ptr]
        w = np.concatenate(
            [
                np.array(layer.rows, np.int16 if variant == "i16" else np.int8).flatten()
                for layer in m.layers
            ]
        )
        b = np.concatenate([np.array(layer.bias, np.int32) for layer in m.layers])
        if variant == "i8":
            b -= np.concatenate(
                [16 * np.array(layer.rows, np.int32).sum(1, dtype=np.int32) for layer in m.layers]
            )
        extra = (m.layers[0].divisor, m.layers[1].divisor, activation_scale(kind))
        y = np.empty((len(x), 10), dtype=np.int32)
        expected = Kernel(m)(x, True)[-1]
    if (
        w.size != 6464
        or b.size != 106
        or y.itemsize != 4
        or w.itemsize != (4 if variant == "fp" else 2 if variant == "i16" else 1)
    ):
        raise ValueError("wrong buffer sizes")
    tail = ()
    lookup_bytes = 0
    if variant == "packed":
        w = np.frombuffer(
            b"".join(pack_trits(v for row in layer.rows for v in row) for layer in m.layers), np.uint8
        )
        table = np.array([unpack_trits(bytes([i]), 5) + (0, 0, 0) for i in range(243)], np.int8)
        if len(w) != 1294 or w.max() > 242:
            raise ValueError("bad packed layer")
        lookup_bytes = table.nbytes
        tail = (table.ctypes.data_as(ptr),)
        func.argtypes = [*func.argtypes, ptr]
    args = (
        x.ctypes.data_as(ptr),
        len(x),
        w.ctypes.data_as(ptr),
        b.ctypes.data_as(ptr),
        *extra,
        y.ctypes.data_as(ptr),
        *tail,
    )
    func(*args)
    error = float(np.abs(y - expected).max())
    diff = int((y.argmax(1) != expected.argmax(1)).sum())
    if diff or error > (1e-4 if variant == "fp" else 0):
        raise AssertionError((kind, variant, diff, error))
    return (lambda: func(*args)), dict(
        max_abs_error=error,
        differing_classes=diff,
        parameter_bytes=w.nbytes + b.nbytes,
        table_bytes=lookup_bytes,
    )


def cleanup_build(directory):
    """Allow Windows compiler subprocesses to release their working directory."""
    if directory.parent != Path(tempfile.gettempdir()).resolve() or not directory.name.startswith(
        "tritlab-"
    ):
        raise ValueError("unexpected compiler directory")
    for delay in (0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
        if delay:
            sleep(delay)
        try:
            for item in directory.iterdir():
                if item.is_file() or item.is_symlink():
                    item.unlink()
            directory.rmdir()
            return
        except FileNotFoundError:
            if not directory.exists():
                return
        except OSError:
            continue
    warnings.warn(f"Compiler files still locked in {directory}", RuntimeWarning, stacklevel=2)


def native_speed():
    temp = Path(tempfile.mkdtemp(prefix="tritlab-")).resolve()
    try:
        lib, flags = build_native(temp)
        try:
            return native_run(lib, flags)
        finally:
            if sys.platform == "win32":
                import _ctypes

                _ctypes.FreeLibrary(lib._handle)
    finally:
        cleanup_build(temp)


def native_run(lib, flags):
    x = load_split("tes")[0].astype(np.uint8)
    tasks = {}
    checks = {}
    for k in ["fp32", *DEPLOY]:
        for v in ["fp"] if k == "fp32" else ["i16", "i8", "sign", "packed"]:
            name = k + "_" + v
            tasks[name], checks[name] = native_calls(lib, k, v, x)
    timings = measure(tasks, units=len(x))
    raw = np.random.default_rng(73).integers(-9841, 9842, 32768, dtype=np.int16)
    vector = raw.ctypes.data_as(ct.c_void_p)
    repeats = 32
    loops = {}
    for name, span in [("binary", 65536), ("ternary", 19683)]:
        func = getattr(lib, name + "_loop")
        func.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
        func.restype = ct.c_int64
        loops[name] = lambda f=func: f(vector, len(raw), repeats)
        expected = ((np.tile(raw, repeats).cumsum(dtype=np.int64) + span // 2) % span - span // 2).sum()
        if loops[name]() != int(expected):
            raise AssertionError(name + " integer mismatch")
    times = measure(loops, units=len(raw) * repeats)
    return dict(
        flags=flags,
        validation=checks,
        batch_us_sample=timings,
        add_us=times,
        adds_per_loop=len(raw) * repeats,
    )


def benchmark(dest=ROOT / "results", *, native=False):
    out = dict(env=host(), python=python_speed())
    if native:
        out["native"] = native_speed()
    save(Path(dest) / "timing.json", out)
    return out
