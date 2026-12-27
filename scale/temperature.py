"""Optional read-only, single-device NVML temperature probe.
Avoid starting a command-line process between short CUDA timing blocks."""

import atexit
import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path


class Sensor:
    def __init__(self):
        if os.name == "nt":
            self.lib = ct.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"))
        else:
            self.lib = ct.CDLL("libnvidia-ml.so.1")
        if self.lib.nvmlInit_v2():
            raise OSError("NVML unavailable")
        try:
            self.device = ct.c_void_p()
            count = ct.c_uint()
            if self.lib.nvmlDeviceGetCount_v2(ct.byref(count)) or count.value != 1:
                raise OSError("Temperature source requires a single GPU")
            if self.lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.device)):
                raise OSError("GPU query unavailable")
        except BaseException:
            self.lib.nvmlShutdown()
            raise
        atexit.register(self.lib.nvmlShutdown)

    def read(self):
        v = ct.c_uint()
        if self.lib.nvmlDeviceGetTemperature(self.device, 0, ct.byref(v)):
            return None
        return v.value if 0 < v.value < 150 else None


@lru_cache(maxsize=1)
def sensor():
    if os.environ.get("TRITLAB_THERMAL", "") != "nvml":
        return None
    try:
        return Sensor()
    except (AttributeError, OSError, KeyError):
        return None


def temperature():
    s = sensor()
    return None if s is None else s.read()


def ready(seconds, limit=80):
    """Bounded wait before an experiment. Never launches a job or changes the device."""
    import time

    from gpu import commit_mib
    from train import telemetry

    end = time.monotonic() + seconds
    count = 0
    last_log = -1e9
    while True:
        reading = telemetry()
        temp = reading.get("temperature.gpu", "")
        util = reading.get("utilization.gpu", "")
        if not temp.isdigit() or not util.isdigit():
            raise RuntimeError("nvidia-smi telemetry unavailable")
        count = count + 1 if int(temp) <= limit and int(util) < 50 else 0
        now = time.monotonic()
        if now - last_log >= 180 or count >= 2 or now >= end:
            print(
                time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "temp",
                temp,
                "util",
                util,
                "free GPU MiB",
                reading["memory.free"],
                "free system commit MiB",
                commit_mib(),
                flush=True,
            )
            last_log = now
        if count >= 2:
            return True
        if now >= end:
            return False
        time.sleep(min(8 if count else 20, end - now))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Read GPU status and wait for load and temperature to fall")
    p.add_argument("--timeout", type=int, default=120)
    args = p.parse_args()
    raise SystemExit(0 if ready(args.timeout) else 11)
