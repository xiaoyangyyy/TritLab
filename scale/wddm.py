"""Windows Performance Counters for an explicitly specified GPU process.
No sampling of unrelated programs. Values are raw bytes at each sample time."""

import ctypes as C
import os


class CounterValue(C.Structure):
    _fields_ = [("status", C.c_uint32), ("value", C.c_int64)]


class Item(C.Structure):
    _fields_ = [("name", C.c_wchar_p), ("v", CounterValue)]


def checked(code):
    if code:
        raise OSError(f"PDH status 0x{code & 0xFFFFFFFF:08x}")


class ProcessVRAM:
    def __init__(self, pid=None):
        if os.name != "nt":
            raise OSError("Requires Windows GPU Performance Counters")
        self.pid = int(pid or os.getpid())
        self.lib = C.WinDLL("pdh")
        self.query = C.c_void_p()
        checked(self.lib.PdhOpenQueryW(None, 0, C.byref(self.query)))
        self.handles = {}
        for key in ("Dedicated Usage", "Shared Usage", "Total Committed"):
            handle = C.c_void_p()
            path = f"\\GPU Process Memory(pid_{self.pid}_*)\\{key}"
            checked(self.lib.PdhAddEnglishCounterW(self.query, path, 0, C.byref(handle)))
            self.handles[key] = handle

    def read(self):
        checked(self.lib.PdhCollectQueryData(self.query))
        res = {}
        for key, handle in self.handles.items():
            size = C.c_uint32()
            count = C.c_uint32()
            fn = self.lib.PdhGetFormattedCounterArrayW
            rc = fn(handle, 0x00000400, C.byref(size), C.byref(count), None)
            if (rc & 0xFFFFFFFF) != 0x800007D2:
                checked(rc)
            buf = C.create_string_buffer(size.value)
            checked(fn(handle, 0x00000400, C.byref(size), C.byref(count), buf))
            items = C.cast(buf, C.POINTER(Item))
            values = [
                items[i].v.value
                for i in range(count.value)
                if items[i].name.startswith(f"pid_{self.pid}_") and items[i].v.status in (0, 1)
            ]
            if not values:
                raise RuntimeError(f"No valid counters for process {self.pid}")
            res[key.split()[0].lower()] = sum(values)
        return res

    def close(self):
        if self.query:
            checked(self.lib.PdhCloseQuery(self.query))
            self.query = None
