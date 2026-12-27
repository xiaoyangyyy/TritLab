"""Optional v0.5 commands. Delay numeric imports until these commands run."""

from pathlib import Path

from .commands import ROOT, write_text

BANK = ROOT / "models/mind"
RESULTS = ROOT / "results/mind"


def setup_model(p):
    p.add_argument(
        "--dataset",
        choices=["digits", "har", "har-offset"],
        default="digits",
        help="手写图像、手机传感器或输入零点调整对照",
    )
    p.add_argument("--kind", choices=["fp32", "tw", "b1", "t3", "t3a3", "int8"], default="t3")
    p.add_argument("--seed", type=int, default=101, choices=range(101, 121), metavar="101..120")
    p.add_argument("--bank", type=Path, default=BANK)
    p.add_argument("--budget", type=int, default=None, help="获取的训练反馈数。默认 128")
    p.add_argument("--active", action="store_true", help="让符号表按覆盖率主动排序")


def register(cmd):
    p = cmd.add_parser("induce", help="从 4,200 行感知谓词或自定义 CSV 学习逻辑并保存知识库")
    p.add_argument("--kind", choices=["fp32", "tw", "b1", "t3", "t3a3", "int8"], default="t3")
    p.add_argument("--seed", type=int, default=101, choices=range(101, 121), metavar="101..120")
    p.add_argument("--bank", type=Path, default=BANK)
    p.add_argument("--csv", type=Path, help="每行四个整数，三个谓词和一个目标，各取 −1、0、1。无表头")
    p.add_argument("--out", type=Path, default=Path("runs/induced.json"))
    p.set_defaults(handler=induction)
    p = cmd.add_parser("discover", help="从 1,200 条未标注样本的中间层向量生成符号和教学会话")
    setup_model(p)
    p.add_argument("--out", type=Path, default=Path("runs/lesson.json"))
    p.set_defaults(handler=discover)
    p = cmd.add_parser("teach", help="追加、修正或撤回反馈。个人教学与配对实验分开")
    p.add_argument("session", type=Path)
    p.add_argument("event", help="事件 ID，重复提交覆盖原记录")
    p.add_argument("--symbol", metavar="S001")
    p.add_argument("--value", type=int, choices=[-1, 1])
    p.add_argument("--retract", action="store_true")
    p.add_argument("--out", type=Path, help="默认更新原会话")
    p.set_defaults(handler=teach)
    p = cmd.add_parser("agent", help="感知输入 → 隐藏层 → 符号 → 规则 → 动作")
    setup_model(p)
    p.add_argument("--session", type=Path, help="读取已有教学会话")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--index", type=int, default=0, help="测试行号，手写 0..1796，传感器 0..2946")
    g.add_argument("--pixels", "--features", help="64 或 561 个 0..16 的整数，以逗号分隔")
    p.add_argument("--gate", type=int, choices=[-1, 0, 1], default=1, help="与路由结论作三值 AND")
    p.add_argument("--kb", type=Path, help="导出本次观测和已学规则为 TLKB4")
    p.add_argument("--asm", type=Path, help="导出部署程序，仅适用于 T3 和 T3A3")
    p.add_argument("--exact", action="store_true", help="额外验证逐位三进制引擎")
    p.set_defaults(handler=agent)
    p = cmd.add_parser("study", help="复现实验。默认读取已训练的 80 个编码器")
    p.add_argument("--bank", type=Path, default=BANK)
    p.add_argument("--out", type=Path, default=Path("runs/study"))
    p.add_argument("--refit", action="store_true", help="从头训练编码器并保存至输出目录")
    p.set_defaults(handler=study)
    p = cmd.add_parser("cross-study", help="手写与传感器两任务、六种数值表示的配对分析")
    p.add_argument("--bank", type=Path, default=ROOT / "models/domain")
    p.add_argument("--main", type=Path, default=BANK, help="主实验的 80 个编码器")
    p.add_argument("--primary", type=Path, default=RESULTS, help="主实验逐样本文件")
    p.add_argument("--out", type=Path, default=Path("runs/domain"))
    p.add_argument("--refit", action="store_true", help="重新训练额外 160 个模型")
    p.add_argument("--audit", action="store_true", help="仅审计 --out 中已有的结果")
    p.set_defaults(handler=cross_study)
    p = cmd.add_parser("offset-study", help="改变传感器输入零点的补充对照。使用全部 120 个配对模型")
    p.add_argument("--bank", type=Path, default=ROOT / "models/offset")
    p.add_argument("--base", type=Path, default=ROOT / "results/domain")
    p.add_argument("--reference", type=Path, default=ROOT / "models/domain")
    p.add_argument("--out", type=Path, default=Path("runs/offset"))
    p.add_argument("--refit", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.set_defaults(handler=offset_study)
    p = cmd.add_parser("verify-mind", help="审计全部配对组、知识推理与 TASM 端到端一致性")
    p.add_argument("--bank", type=Path, default=BANK)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument(
        "--full", action="store_true", help="检查全部 1,797 张图及逐位三进制。默认抽前 24 张"
    )
    p.add_argument("--out", type=Path)
    p.set_defaults(handler=verify)


def load_model(a):
    from tritlab.network import Model

    bank = ROOT / "models/domain/digits" if a.bank == BANK and a.kind in ("int8", "t3a3") else a.bank
    sensor = getattr(a, "dataset", "digits") != "digits"
    if sensor:
        bank = (
            (ROOT / ("models/domain/har" if a.dataset == "har" else "models/offset"))
            if a.bank == BANK
            else a.bank
        )
    model = Model.read(bank / f"{a.seed}-{a.kind}.tln")
    if model.kind != a.kind or model.dims != ((561, 64, 32, 4) if sensor else (64, 64, 32, 8)):
        raise ValueError("unexpected encoder")
    return model


def discover(a):
    from .session import create

    session = create(load_model(a), a.seed, 128 if a.budget is None else a.budget, a.active, a.dataset)
    session.save(a.out)
    return {**session.summary(), "session": str(a.out)}


def induction(a):
    from .induction import induce, infer_from_perception

    if a.csv:
        import numpy as np

        if a.csv.resolve() == a.out.resolve():
            raise ValueError("输入和输出文件不能同名")
        data = np.loadtxt(a.csv, dtype=str, delimiter=",", ndmin=2, encoding="utf-8-sig").astype(
            np.int64
        )
        if data.shape[1] != 4:
            raise ValueError("需要四列数据")
        trained, record = induce(data[:, :3], data[:, 3])
        kb = trained.export(names=("a", "b", "c"), goal="result")
    else:
        trained, record = infer_from_perception(load_model(a), a.seed)
        kb = trained.export()
    kb.save(a.out)
    return {**record, "rule": kb.rules[0], "knowledge": str(a.out)}


def teach(a):
    from .session import Session
    from .symbols import symbol

    original = Session.load(a.session)
    if a.retract:
        if a.symbol or a.value is not None:
            raise ValueError("撤回时无需指定符号或结果")
        session = original.retract(a.event)
    else:
        names = [symbol(i) for i in range(len(original.book.vectors))]
        if a.symbol not in names or a.value is None:
            raise ValueError("请提供已有的 --symbol S001 和 --value 1 或 -1")
        session = original.amend(a.event, names.index(a.symbol), a.value)
    session.save(a.out or a.session)
    before = original.summary()["rules"]
    after = session.summary()["rules"]
    changes = {
        k: [before.get(k, 0), after.get(k, 0)]
        for k in sorted(set(before) | set(after))
        if before.get(k, 0) != after.get(k, 0)
    }
    return {**session.summary(), "changes": changes}


def agent(a):
    from tritlab.asm import assemble
    from tritlab.train import load_split
    from tritlab.vm import VM

    from .session import Session, create
    from .symbols import grounded, lower_policy

    if a.session and (a.active or a.budget is not None):
        raise ValueError("已有会话不能同时重选反馈")
    if a.kind not in ("t3", "t3a3") and (a.asm or a.exact):
        raise ValueError("仅 T3 和 T3A3 能导出端到端整数程序")
    paths = [p.resolve() for p in (a.session, a.kb, a.asm) if p]
    if len(paths) != len(set(paths)):
        raise ValueError("会话、知识库和汇编文件不能同名")
    model = load_model(a)
    s = (
        Session.load(a.session)
        if a.session
        else create(model, a.seed, 128 if a.budget is None else a.budget, a.active, a.dataset)
    )
    if a.pixels is not None:
        image = list(map(int, a.pixels.split(",")))
    else:
        if a.dataset == "digits":
            x, _ = load_split("tes")
        else:
            from .domains import har

            x, _ = har()[-1]
        if not 0 <= a.index < len(x):
            raise ValueError(f"样本范围 0..{len(x) - 1}")
        image = x[a.index].tolist()
    if len(image) != model.width or not all(0 <= v <= 16 for v in image):
        raise ValueError(f"需要 {model.width} 个 0..16 的整数")
    f = s.feedback
    result = grounded(s.book, f, model, image, a.gate)
    kb = result.pop("knowledge")
    result.update(
        kind=model.kind,
        dataset=a.dataset,
        seed=a.seed,
        events=len(s.events),
        gate=a.gate,
        route=kb.infer()["values"]["route"],
        action=kb.infer()["value"],
    )
    if a.kind in ("t3", "t3a3"):
        program = lower_policy(s.book, f, model, image, a.gate)
        expected = [int(result["nearest"][1:]), int(result["accepted"]), result["action"]]
        engines = {"trit": {}, "binary": {"binary": True}}
        if a.exact:
            engines["exact"] = {"exact": True}
        for name, opts in engines.items():
            vm = VM(
                assemble(program, binary=opts.get("binary", False)), exact=opts.get("exact", False)
            ).run()
            if vm.out != expected or vm.sticky:
                raise AssertionError((name, vm.out, expected))
        result.update(verified=list(engines), out=expected)
        if a.asm:
            write_text(a.asm, program)
    if a.kb:
        kb.save(a.kb)
    return result


def study(a):
    from .audit import export_demo
    from .protocol import fit_bank
    from .study import run
    from .supplement import supplement

    bank = a.out / "models" if a.refit else a.bank
    if a.refit:
        fit_bank(bank)
    report = run(a.out, bank)
    export_demo(a.out, bank)
    supplement(a.out, bank)
    return dict(pairs=len(report["seeds"]), summary=str(a.out / "summary.json"), bank=str(bank))


def verify(a):
    from tritlab.research import save

    from .audit import pipeline, review, rule_checks

    result = dict(
        rules=rule_checks(),
        paired=review(a.results, a.bank),
        pipeline=pipeline(a.results, a.bank, exact=a.full, count=None if a.full else 24),
    )
    if a.out:
        save(a.out, result)
    return result


def cross_study(a):
    from tritlab.research import save

    from . import diagnosis
    from .domains import fit, review, run

    if a.audit and a.refit:
        raise ValueError("重训和仅审计不能同时启用")
    if not a.audit:
        bank = a.out / "models" if a.refit else a.bank
        if a.refit:
            fit(bank)
        run(a.out, bank, a.main)
        diagnosis.run(a.out, bank, a.main)
    result = review(a.out, a.primary)
    result["diagnosis"] = diagnosis.review(a.out)
    if not a.audit:
        save(a.out / "audit.json", result)
    return result


def offset_study(a):
    from . import offset

    if a.audit and a.refit:
        raise ValueError("重训和仅审计不能同时启用")
    if not a.audit:
        bank = a.out / "models" if a.refit else a.bank
        if a.refit:
            offset.fit(bank)
        offset.run(a.out, bank, a.base, a.reference)
    return offset.review(a.out, a.base)
