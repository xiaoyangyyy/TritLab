"""Package the read-only experiment record with portable files and a byte manifest."""

import argparse
import hashlib
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from check_files import check
from spec import ROOT

TITLE = "TritLab-Scale"
DOC = TITLE + "-Report.md"
APP = TITLE + ".html"


def bundle():
    files = set()

    def add(pattern, count=None):
        items = [p for p in ROOT.glob(pattern) if p.is_file()]
        if not items or count is not None and len(items) != count:
            raise ValueError(f"{pattern}: found {len(items)}, expected {count or 'at least one'}")
        files.update(items)

    for pattern in (
        "*.py",
        "*.md",
        "*.js",
        "*.cuh",
        "engine.cu",
        "integer.cu",
        "scale.css",
        "scale.html",
        APP,
        "requirements.txt",
        "pyproject.toml",
        ".clang-format",
        "data/tiny.txt",
        "tables/*.csv",
        "tables/*.json",
        "checks/*.json",
        "checks/*.npz",
        "checks/*.tdl",
    ):
        add(pattern)
    files.discard(ROOT / "smoke.py")
    if not {
        ROOT / APP,
        ROOT / DOC,
        ROOT / "report.in.md",
        ROOT / "DATA.md",
        ROOT / "README.md",
    }.issubset(files):
        raise ValueError("documents missing")
    for sub, n in (("runs", 564), ("lr_half", 180), ("lr_quarter", 180)):
        for ext in ("npz", "json"):
            add(f"{sub}/d*-*.{ext}", n)
    add("runs/weights/*.tdl", 16)
    add("runs/slots/32MiB/*.slot", 5)
    add("examples/1MiB/*.slot", 5)
    add("arithmetic/d*-*.json", 29)
    add("memory/d*-*.json", 282)
    return sorted(files)


def inventory(files):
    lines = []
    for p in files:
        with p.open("rb") as f:
            h = hashlib.file_digest(f, "sha256").hexdigest()
        lines.append(h + "  " + p.relative_to(ROOT).as_posix() + "\n")
    return "".join(lines)


def archive(dest, files, prefix):
    tmp = dest.with_suffix(".zip.part")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, prefix + "/" + p.relative_to(ROOT).as_posix())
        z.writestr(prefix + "/SHA256SUMS", inventory(files))
    with ZipFile(tmp) as z:
        if len(z.namelist()) != len(set(z.namelist())) or z.testzip() is not None:
            raise ValueError("archive did not verify")
    os.replace(tmp, dest)
    print(dest.name, len(files), "files", dest.stat().st_size, "bytes", flush=True)


def package(out, recheck):
    files = bundle()
    if any(p.resolve() == (out / p.name).resolve() for p in [ROOT / DOC, ROOT / APP]):
        raise ValueError("write to a separate output directory")
    out.mkdir(exist_ok=True, parents=True)
    primary = out / (TITLE + ".zip")
    archive(primary, files, TITLE)
    tab = [
        p
        for p in files
        if p.parent == ROOT / "tables"
        or p.name in {"DATA.md", DOC, "ARITHMETIC.md", "PROTOCOL.md", "EXTENSION.md", "check_files.py"}
    ]
    archive(out / (TITLE + "-Data.zip"), tab, TITLE + "-Data")
    for n in [DOC, APP]:
        disposable = out / (n + ".part")
        disposable.write_bytes((ROOT / n).read_bytes())
        os.replace(disposable, out / n)
    if recheck:
        recheck.mkdir(exist_ok=False, parents=True)
        with ZipFile(primary) as z:
            z.extractall(recheck)
        check(recheck / TITLE)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "release")
    p.add_argument("--recheck", type=Path)
    a = p.parse_args()
    package(a.out, a.recheck)
