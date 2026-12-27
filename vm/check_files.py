"""Audit the unmodified files in an extracted TritLab release."""

import hashlib
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
bad = []
manifest = root / "SHA256SUMS"
lines = manifest.read_text(encoding="utf8").splitlines()
for line in lines:
    expected, name = line.split("  ", 1)
    p = (root / name).resolve()
    if (
        not p.is_relative_to(root)
        or not p.is_file()
        or hashlib.sha256(p.read_bytes()).hexdigest() != expected
    ):
        bad.append(name)
if bad:
    print("Missing or changed:", *bad, sep="\n")
    sys.exit(1)
print(f"Verified {len(lines)} files")
