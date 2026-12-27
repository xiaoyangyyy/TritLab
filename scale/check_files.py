"""Verify every shipped file. Additional local files and CUDA builds are allowed."""

import hashlib
from pathlib import Path


def check(root):
    root = root.resolve()
    found = set()
    for line in (root / "SHA256SUMS").read_text("utf8").splitlines():
        expected, name = line.split("  ", 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path in found:
            raise ValueError(name)
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError("SHA256 mismatch: " + name)
        found.add(path)
    if not found:
        raise ValueError("empty inventory")
    print(len(found), "files verified")


if __name__ == "__main__":
    check(Path(__file__).resolve().parent)
