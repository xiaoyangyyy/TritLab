"""Minimal typed owner for a single CUDA stream, time events and explicit device arena."""

import ctypes as ct
import os
import time

import numpy as np

from build_cuda import EXT, OUT, build
from spec import WORKSPACE

if (
    os.name == "nt"
    and "CUDA_PATH" in os.environ
    and os.path.isdir(os.path.join(os.environ["CUDA_PATH"], "bin"))
):
    _cuda_bin = os.add_dll_directory(os.path.join(os.environ["CUDA_PATH"], "bin"))


def commit_mib():
    if os.name == "nt":
        state = (ct.c_uint64 * 8)()
        state[0] = 64
        if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(state)):
            raise OSError("GlobalMemoryStatusEx")
        return state[4] >> 20
    with open("/proc/meminfo") as f:
        return int(next(line.split()[1] for line in f if line.startswith("MemAvailable:"))) // 1024


class Buf:
    def __init__(self, arena, offset, n):
        self.arena, self.offset, self.n = arena, offset, n

    def at(self, k, n=None):
        if n is None:
            n = self.n - k
        if k < 0 or n < 0 or k + n > self.n:
            raise ValueError("offset out of range")
        return Buf(self.arena, self.offset + k, n)

    @property
    def _as_parameter_(self):
        if not self.arena.ptr.value:
            raise ValueError("device allocation is not active")
        return ct.c_void_p(self.arena.ptr.value + self.offset)

    def put(self, x):
        v = np.ascontiguousarray(x)
        if v.nbytes > self.n or v.nbytes >= 2**31:
            raise ValueError("upload too large")
        self.arena.gpu.call("put", self, ct.c_void_p(v.ctypes.data), v.nbytes)

    def get(self, shape=None, dtype=np.float32):
        x = np.empty(shape if shape is not None else self.n // np.dtype(dtype).itemsize, dtype=dtype)
        if x.nbytes > self.n or x.nbytes >= 2**31:
            raise ValueError("readback too large")
        self.arena.gpu.call("get", ct.c_void_p(x.ctypes.data), self, x.nbytes)
        return x

    def wipe(self):
        self.arena.gpu.call("wipe", self, self.n)


class HostPressure(MemoryError):
    """Leave a partially trained experimental run out of the result set."""


def check_commit():
    floor = int(os.environ.get("TRITLAB_COMMIT_FLOOR", "0"))
    if floor > 0:
        available = commit_mib()
        if available < floor:
            raise HostPressure(f"Host commit {available} MiB below reserve {floor} MiB")


class Arena:
    def __init__(self, gpu, workspace=WORKSPACE):
        self.gpu = gpu
        self.ptr = ct.c_ulonglong()
        self.size = 0
        self.workspace = workspace
        self.plan = {}
        if workspace:
            self.buf("workspace", workspace, 1)

    def buf(self, key, count, unit=4):
        if key in self.plan or self.ptr.value or count <= 0:
            raise ValueError(key)
        n = count * unit
        self.plan[key] = n
        self.size = (self.size + 255) // 256 * 256
        out = Buf(self, self.size, n)
        self.size += n
        return out

    def open(self, margin=None):
        self.size = (self.size + 255) // 256 * 256
        if margin is None:
            margin = 112 if self.size < 48 << 20 else 196
        self.free = self.gpu.free()
        self.commit = commit_mib()
        if self.size > self.free - (512 << 20):
            raise MemoryError("low free VRAM")
        if os.name == "nt" and self.size > (self.commit - margin) * 2**20:
            raise MemoryError(
                f"insufficient commit, {self.commit} MiB available for {self.size / 2**20:.0f} + {margin} MiB"
            )
        self.gpu.call("allocate", ct.byref(self.ptr), ct.c_size_t(self.size), self.workspace)
        self.after = self.gpu.free()
        try:
            check_commit()
        except HostPressure:
            self.close()
            raise

    def stats(self):
        return dict(
            arena=self.size,
            workspace=self.workspace,
            cuda_delta=self.free - self.after,
            available=self.free,
            commit_before_MiB=self.commit,
            parts=self.plan,
        )

    def close(self):
        if self.ptr.value:
            self.gpu.call("release")
            self.ptr.value = 0


class GPU:
    def __init__(self, library="engine"):
        if library not in ("engine", "integer"):
            raise ValueError(library)
        self.library = library
        lib = OUT / (library + EXT)
        if not lib.exists():
            build(library)
        self.lib = ct.CDLL(str(lib))
        info = (ct.c_int * 3)()
        self.call("start", info)
        self.version = dict(zip(("driver_api", "runtime", "cublas"), info))
        self.closed = False

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*(ct.c_float(a) if isinstance(a, float) else a for a in args))
        if rc:
            source = "cuBLAS" if rc >= 10000 else "CUDA"
            raise RuntimeError(f"{name}: {source} {rc % 10000 if rc >= 10000 else rc}")

    def free(self):
        a = (ct.c_ulonglong * 2)()
        self.call("mem", a)
        return a[0]

    def capture(self, fn):
        self.call("cleargraph")
        self.call("capture")
        fn()
        self.call("seal")

    def timed(self, count):
        z = ct.c_float()
        self.call("syncgpu")
        t = time.perf_counter()
        self.call("begin_time")
        self.call("repeat", count)
        self.call("end_time", ct.byref(z))
        return z.value, (time.perf_counter() - t) * 1000

    def close(self):
        if not self.closed:
            self.call("finish")
            self.closed = True
