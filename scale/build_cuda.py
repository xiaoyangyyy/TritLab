"""Build the CUDA backend locally. No downloads or global configuration."""

import os
import subprocess as sp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "build"
EXT = ".dll" if os.name == "nt" else ".so"


def build(name="engine", arch=None):
    OUT.mkdir(exist_ok=True)
    if arch is None:
        arch = os.environ.get("TRIT_ARCH")
    if arch is None:
        arch = (
            sp.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
            )
            .splitlines()[0]
            .strip()
            .replace(".", "")
        )
    if not (arch.isdigit() and name.isidentifier()):
        raise ValueError("Bad architecture or target")
    src = HERE / (name + ".cu")
    if not src.is_file():
        raise FileNotFoundError(src)
    out = OUT / (name + EXT)
    flags = [
        "nvcc",
        "-std=c++17",
        "-O3",
        "-arch=sm_" + arch,
        "--shared",
        str(src),
        "-lcublas",
        "-o",
        name + EXT,
    ]
    if os.name == "nt":
        vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        vs = sp.check_output(
            [
                str(vswhere),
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
        init = Path(vs) / "VC/Auxiliary/Build/vcvars64.bat"
        if not init.is_file():
            raise FileNotFoundError("Visual Studio C++ tools required")
        flags += [
            "-allow-unsupported-compiler",
            "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
            "-Xcompiler",
            "/utf-8",
        ]
        cmd = f'call "{init}" >nul && ' + sp.list2cmdline(flags)
        sp.run('cmd.exe /d /s /c "' + cmd + '"', cwd=OUT, check=True)
    else:
        sp.run(flags + ["-Xcompiler", "-fPIC"], cwd=OUT, check=True)
    return out


if __name__ == "__main__":
    print(build(*sys.argv[1:]))
