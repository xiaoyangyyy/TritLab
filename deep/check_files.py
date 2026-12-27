"""Verify the release tree without importing PyTorch."""

import hashlib
import sys
from pathlib import Path


def verify(base):
    base = base.resolve()
    count = 0
    seen = set()
    for row in (base / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected, relative = row.split("  ", 1)
        path = (base / relative).resolve()
        if not path.is_relative_to(base) or path in seen:
            raise ValueError("invalid manifest path")
        seen.add(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("rb") as src:
            actual = hashlib.file_digest(src, "sha256").hexdigest()
        if actual != expected:
            raise ValueError("File changed: " + relative)
        count += 1
    if count == 0:
        raise ValueError("empty manifest")
    print("Verified", count, "files")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
