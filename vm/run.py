#!/usr/bin/env python3
"""TritLab command line. Run from the extracted project or use an absolute path."""

import argparse
import json
import os
import sys
import unittest
from pathlib import Path

# Use the same thread count in every NumPy experiment. No global settings changed.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="backslashreplace")
from tritlab import __version__, rom  # noqa: E402
from tritlab.asm import ISA, assemble, literal  # noqa: E402
from tritlab.numeric import Format, encode  # noqa: E402
from tritlab.vm import VM, Budget, Fault  # noqa: E402

ROOT = Path(__file__).resolve().parent
FULL = (ROOT / "tritlab/network.py").is_file()


def print_json(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def read_program(path, binary=False, overflow=None):
    path = Path(path)
    if path.suffix.lower() == ".trm":
        if binary or overflow is not None:
            raise ValueError("ROM 自带字长与溢出策略。请对 TASM 源文件使用这些选项")
        return rom.loads(path.read_bytes())
    return assemble(path.read_text(encoding="utf-8-sig"), binary=binary, overflow=overflow)


def execute(a):
    p = read_program(a.file, a.binary, a.overflow)
    values = {}
    for pair in a.set:
        k, sep, v = pair.partition("=")
        if not sep:
            raise ValueError("--set 需要以 地址=值 指定")
        values[literal(k)] = literal(v)
    if any(i < 0 or i >= len(p.code) for i in a.stop):
        raise ValueError("断点地址越界")
    if any(i < 0 or i >= p.size for i in a.watch):
        raise ValueError("监视地址越界")
    if a.budget < 1:
        raise ValueError("执行步数上限应大于零")
    debug = a.step or bool(a.stop)
    vm = VM(p, exact=a.exact, history=4096 if debug else 0, packed=a.packed or a.exact).reset(values)

    def regs():
        for i, x in enumerate(vm.r):
            print(f" R{i}   {p.fmt.display(x)}   {x:>10}")
        print(f" ACC  {p.fmt.display(vm.acc, True)}   {vm.acc}")
        print(f" PC={vm.pc}  S={vm.s:+}  OV={vm.ov:+}  sticky={int(vm.sticky)}  steps={vm.steps}")
        for i in a.watch:
            print(f" M[{i}] = {vm.mem[i]}")

    def trace(v, ins):
        print(
            f" {v.steps:05d}  L{ins.line:<4d} {str(ins):25} → PC {v.pc:<5} "
            f"ACC {v.acc:<7} R={v.r}  S={v.s:+} OV={v.ov:+}"
            + (f"  M[{v.last_store[0]}] ← {v.last_store[1]}" if v.last_store else "")
        )

    interactive = debug and sys.stdin.isatty()
    if a.json and debug:
        raise ValueError("--json 和交互调试不能同时使用")
    if interactive:
        stepping = a.step
        print("回车 单步 | c 继续 | u 回退 | r 寄存器 | m 地址 | q 结束")
        for _ in range(a.budget):
            if vm.halted:
                break
            if stepping or vm.pc in a.stop:
                if vm.pc >= len(p.code):
                    raise Fault(vm.pc, None, "缺少 HALT")
                stepping = True
                while True:
                    cmd = input(f"[{vm.pc:04d}] {p.code[vm.pc]} > ").strip().lower()
                    if cmd == "q":
                        return
                    if cmd == "u":
                        if not vm.back():
                            print("没有可回退的记录")
                    elif cmd == "r":
                        regs()
                    elif cmd.startswith("m "):
                        idx = literal(cmd[2:].strip())
                        if not 0 <= idx < p.size:
                            print("地址越界")
                        else:
                            print(f"M[{idx}]={vm.mem[idx]}")
                    elif cmd in ("", "s", "c"):
                        stepping = cmd != "c"
                        break
                    else:
                        print("可用命令 s / c / u / r / m 地址 / q")
            ins = vm.step()
            if stepping or a.trace:
                trace(vm, ins)
        if not vm.halted:
            raise Budget(vm.pc, None, "超过执行预算")
    else:
        vm.run(a.budget, breaks=a.stop, observer=trace if (a.trace or a.step) and not a.json else None)
    if a.json:
        print_json({**vm.state(), "watch": {i: vm.mem[i] for i in a.watch}})
    else:
        print(
            "HALT" if vm.halted else "暂停",
            f"· {p.fmt.width} {'trit' if not a.binary else 'bit'} · {p.fmt.overflow}",
        )
        regs()
        print(" OUT", vm.out)
        if vm.packed:
            print(" RAM", vm.mem.nbytes, "bytes")
    if a.dump:
        from tritlab.memory import PackedRAM

        packed = vm.mem if vm.packed else PackedRAM.load(p.fmt, vm.mem)
        a.dump.write_bytes(bytes(packed))


def training(a):
    from tritlab.network import DEPLOY, compile_model
    from tritlab.research import save
    from tritlab.train import Kernel, load_split, scores, train

    dims = (64, *a.hidden, 10)
    if not 1 <= len(a.hidden) <= 6 or not all(1 <= v <= 512 for v in a.hidden):
        raise ValueError("隐藏层为 1 至 6 层，每层 1 至 512 个单元")
    if a.kind in DEPLOY and dims[0] + sum((a0 + 2) * b for a0, b in zip(dims, dims[1:])) > 1000000:
        raise ValueError("网络超出 1,000,000 字 RAM，请缩小隐藏层")
    if a.seed < 0 or not 0 < a.lr <= 1:
        raise ValueError("种子为非负整数，学习率应在 (0, 1] 内")

    def show(m):
        if not m["epoch"] % 5 or m["epoch"] == a.epochs:
            print(
                f"epoch {m['epoch']:3}   validation acc {m['acc']:7.2%}   loss {m['loss']:.5f}",
                flush=True,
            )

    r = train(a.kind, a.seed, a.epochs, dims=dims, batch=a.batch, lr=a.lr, progress=show)
    folder = a.out
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / a.kind
    target.with_suffix(".tln").write_bytes(r.model.dumps())
    if a.kind in DEPLOY:
        dep = compile_model(r.model)
        target.with_suffix(".tasm").write_text(dep.source, encoding="utf8")
        target.with_suffix(".trm").write_bytes(rom.dumps(dep.program()))
    x, y = load_split("tes")
    test = scores(Kernel(r.model)(x), y)
    summary = dict(
        kind=a.kind,
        shape=dims,
        seed=a.seed,
        epochs=a.epochs,
        lr=a.lr,
        batch=a.batch,
        best_epoch=r.best_epoch,
        seconds=r.seconds,
        bytes=len(r.model.dumps()),
        test=test,
    )
    save(target.with_suffix(".json"), dict(summary, curve=r.history))
    print_json(summary)
    print(f"保存至 {folder.resolve()}")


def predict(a):
    from tritlab.network import Model, compile_model

    if a.pixels is None:
        with (ROOT / "data/optdigits.tes").open() as f:
            line = next((row for i, row in enumerate(f) if i == a.index), None)
        if line is None:
            raise ValueError("样本编号 0..1796")
        *px, label = map(int, line.split(","))
    else:
        px = list(map(int, a.pixels.split(",")))
        label = None
    model = Model.read(a.model)
    if len(px) != model.width or not all(0 <= v <= 16 for v in px):
        raise ValueError(f"需要 {model.width} 个 0..16 的整数")
    if a.engine == "numpy":
        from tritlab.train import Kernel

        values = Kernel(model)([px])[0].tolist()
        print_json(
            dict(model=model.kind, logits=values, prediction=values.index(max(values)), label=label)
        )
        return
    expected = model.integer_trace(px)
    dep = compile_model(model, px)
    if a.export:
        a.export.write_text(dep.source, encoding="utf-8")
    vm = VM(dep.program(a.engine == "binary"), exact=a.engine == "exact").run()
    actual = [vm.mem[i : i + n] for i, n in dep.regions]
    if expected != actual or vm.sticky:
        raise AssertionError("VM and model differ")
    print_json(
        dict(
            model=model.kind,
            shape=model.dims,
            engine=a.engine,
            steps=vm.steps,
            ram=dep.words,
            prediction=vm.out[0],
            label=label,
            scores=actual[-1],
            layers_equal=True,
        )
    )


def validate(a):
    from tritlab.validation import crosscheck, numcheck

    result = dict(
        math=numcheck(a.full),
        differential=crosscheck(
            a.cases if a.cases is not None else (5000 if a.full else 200),
            models=FULL and a.full,
            node=a.node,
        ),
    )
    if FULL and a.full:
        from tritlab.research import verify_deploy

        result["deploy"] = [verify_deploy(k, dest=None) for k in ("t3", "t3a3")]
    if a.out:
        a.out.parent.mkdir(exist_ok=True, parents=True)
        a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print_json(result)


def main():
    p = argparse.ArgumentParser(description=f"TritLab {__version__} · 平衡三进制计算实验室")
    p.add_argument("--version", action="version", version=__version__)
    cmds = p.add_subparsers(dest="cmd")
    from mind.commands import add_parsers

    add_parsers(cmds)
    cpu = cmds.add_parser("run", help="执行 .tasm 或 .trm 程序")
    cpu.add_argument("file", type=Path)
    cpu.add_argument("--binary", action="store_true", help="二补码对照引擎")
    cpu.add_argument("--exact", action="store_true", help="三进制逐位算术")
    cpu.add_argument("--packed", action="store_true", help="紧凑内存，逐位模式默认启用")
    cpu.add_argument("--dump", type=Path, help="将最终内存导出为紧凑字节流")
    cpu.add_argument("--overflow", choices=("wrap", "sat", "trap"))
    cpu.add_argument("--set", action="append", default=[], metavar="ADDR=VALUE")
    cpu.add_argument("--watch", type=int, action="append", default=[], metavar="ADDR")
    cpu.add_argument("--break", dest="stop", type=int, action="append", default=[], metavar="PC")
    cpu.add_argument("--budget", type=int, default=100000)
    cpu.add_argument("--step", action="store_true")
    cpu.add_argument("--trace", action="store_true")
    cpu.add_argument("--json", action="store_true")
    for name in ("asm", "disasm"):
        cmd = cmds.add_parser(name, help="汇编为 TR02" if name == "asm" else "反汇编 TR02")
        cmd.add_argument("source", type=Path)
        cmd.add_argument("dest", type=Path)
    number = cmds.add_parser("number", help="十进制、二补码与平衡三进制互转")
    number.add_argument("value")
    number.add_argument("--width", type=int, default=9, choices=[3, 6, 9, 18, 27])
    cmds.add_parser("isa", help="指令签名表")
    cmds.add_parser("fit", help="在合成回放数据上搜索 27 种三值权重")
    cmds.add_parser("test", help="运行单元与集成测试")
    check = cmds.add_parser("verify", help="差分验证，可加入 Node.js 和全量网络")
    check.add_argument("--full", action="store_true")
    check.add_argument("--node", action="store_true")
    check.add_argument("--cases", type=int)
    check.add_argument("--out", type=Path)
    if FULL:
        from tritlab.network import KINDS

        t = cmds.add_parser("train", help="训练并导出多层网络，需要 NumPy")
        t.add_argument("--kind", choices=KINDS, default="t3")
        t.add_argument("--epochs", type=int, default=60)
        t.add_argument("--seed", type=int, default=17)
        t.add_argument("--lr", type=float, default=0.006)
        t.add_argument("--batch", type=int, default=128)
        t.add_argument("--hidden", nargs="+", type=int, default=[64, 32])
        t.add_argument("--out", type=Path, default=Path("runs/train"))
        d = cmds.add_parser("predict", help="让虚拟机识别手写数字")
        d.add_argument("--index", type=int, default=0)
        d.add_argument("--pixels", help="64 个 0..16 整数，以逗号分隔")
        d.add_argument("--model", type=Path, default=ROOT / "models/t3.tln")
        d.add_argument("--engine", choices=("exact", "fast", "binary", "numpy"), default="fast")
        d.add_argument("--export", type=Path, help="导出含样本的 TASM")
        e = cmds.add_parser("experiment", help="重新训练六组网络并执行配对评估")
        e.add_argument("--out", type=Path, default=Path("runs/experiment"))
        b = cmds.add_parser("bench", help="微基准与端到端网络计时")
        b.add_argument("--native", action="store_true", help="编译 AVX2 C++ 内核后再计时")
        b.add_argument("--out", type=Path, default=Path("runs/bench"))
    a = p.parse_args()
    if a.cmd is None:
        print(f"TritLab {__version__} · {len(ISA)} 条指令 · 默认示例")
        execute(p.parse_args(["run", str(ROOT / "examples/add.tasm"), "--trace", "--watch", "2"]))
        print("python run.py --help")
    elif hasattr(a, "handler"):
        print_json(a.handler(a))
    elif a.cmd == "run":
        execute(a)
    elif a.cmd in ("asm", "disasm"):
        if a.source.resolve() == a.dest.resolve():
            raise ValueError("源文件与输出不能相同")
        if a.cmd == "asm":
            a.dest.write_bytes(rom.dumps(assemble(a.source.read_text(encoding="utf-8-sig"))))
        else:
            a.dest.write_text(rom.loads(a.source.read_bytes()).listing(), encoding="utf8")
    elif a.cmd == "number":
        n = literal(a.value)
        print(
            n, encode(n, a.width), Format(2, {3: 8, 6: 16, 9: 16, 18: 32, 27: 64}[a.width]).display(n)
        )
    elif a.cmd == "isa":
        print("\n".join(f"{k:7} {v}" for k, v in ISA.items()))
    elif a.cmd == "test":
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    elif a.cmd == "fit":
        from tritlab.learning import fit

        print_json(fit())
    elif a.cmd == "verify":
        validate(a)
    elif a.cmd == "train":
        training(a)
    elif a.cmd == "predict":
        predict(a)
    elif a.cmd == "experiment":
        from tritlab.research import experiment

        experiment(a.out / "results", a.out / "models")
    elif a.cmd == "bench":
        from tritlab.bench import benchmark

        benchmark(a.out, native=a.native)
        print(a.out / "timing.json")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ModuleNotFoundError as e:
        print(
            f"缺少模块 {e.name}。训练与性能测试可用 python -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        sys.exit(2)
    except (ValueError, Fault, OSError, OverflowError, EOFError) as e:
        print(f"TritLab · {e}", file=sys.stderr)
        sys.exit(2)
