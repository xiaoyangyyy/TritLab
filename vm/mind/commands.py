"""Command-line entry points. The knowledge base works without NumPy."""

from pathlib import Path

from .knowledge import Knowledge, truth_check

ROOT = Path(__file__).resolve().parents[1]
EXT = (ROOT / "mind/symbols.py").is_file()


def add_parsers(commands):
    c = commands.add_parser("reason", help="载入三值知识库，推理、反事实检查并导出 TASM")
    c.add_argument("file", type=Path, nargs="?", default=ROOT / "knowledge/parcel.json")
    c.add_argument(
        "--set", action="append", default=[], metavar="NAME:SOURCE=TRIT", help="更新一个来源的证据"
    )
    c.add_argument(
        "--retract",
        action="append",
        default=[],
        metavar="NAME:SOURCE",
        help="撤回一个来源，先于 --set 执行",
    )
    c.add_argument(
        "--what-if",
        action="append",
        default=[],
        metavar="NAME=TRIT",
        help="临时替换整个输入，不写入保存文件",
    )
    c.add_argument("--save", type=Path, help="保存更新后的 TLKB4 文件")
    c.add_argument("--asm", type=Path, help="导出更新后的知识库程序，不包含临时假设")
    c.add_argument("--sweep", action="store_true", help="穷举 1 万行以内的三值真值表")
    c.set_defaults(handler=reason)
    if EXT:
        from .advanced import register

        register(commands)


def parse_pair(kv, separator):
    k, sep, v = kv.partition(separator)
    if not sep or not k or not v:
        raise ValueError("参数格式不正确 " + kv)
    return k, v


def write_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf8", newline="\n")


def reason(a):
    kb = Knowledge.load(a.file)
    for item in a.retract:
        kb.retract(*parse_pair(item, ":"))
    for item in a.set:
        key, v = parse_pair(item, "=")
        kb.observe(*parse_pair(key, ":"), int(v))
    overrides = {k: int(v) for k, v in (parse_pair(item, "=") for item in a.what_if)}
    base = kb.infer()
    answer = {**base, "alternatives": kb.alternatives()}
    if overrides:
        answer["what_if"] = kb.infer(overrides)
    if a.sweep:
        answer["truth_check"] = truth_check(kb)
    artifact = kb.compile()
    for opts in ({"binary": True}, {"exact": True}):
        vm = artifact.machine(**opts).run()
        if vm.out != [base["value"]] or vm.sticky:
            raise AssertionError("knowledge and VM disagree")
    answer["tasm"] = {"instructions": len(vm.p.code), "output": vm.out, "verified": ["exact", "binary"]}
    if a.asm:
        if a.asm.resolve() in {a.file.resolve(), a.save.resolve() if a.save else None}:
            raise ValueError("知识库和汇编文件不能同名")
        write_text(a.asm, artifact.source)
    if a.save:
        kb.save(a.save)
    return answer
