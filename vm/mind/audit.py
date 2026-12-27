"""Independent checks of rule propagation, table lowering, and experiment outcomes."""

import itertools
import json
from pathlib import Path

import numpy as np

from tritlab import rom
from tritlab.asm import assemble
from tritlab.network import Model, compile_model
from tritlab.vm import VM

from .knowledge import Knowledge, parcel, truth_check
from .protocol import ROOT, SPECIAL, load_split, transfer_data
from .reason import TRUTH, completions, tri_formula, two_rail
from .symbols import Dictionary, Feedback, grounded, hidden, lower_policy, symbol


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def demo(folder=ROOT / "results/mind", bank=ROOT / "models/mind", kind="t3"):
    folder = Path(folder)
    m = Model.read(Path(bank) / f"{SPECIAL}-{kind}.tln")
    d = Dictionary.from_dict(read(folder / f"dictionary-{kind}.json"))
    f = Feedback.from_dict(read(folder / f"evidence-{kind}.json"))
    return m, d, f


def export_demo(folder=ROOT / "results/mind", bank=ROOT / "models/mind"):
    folder = Path(folder)
    m, d, f = demo(folder, bank)
    x, _ = load_split("tes")
    program = lower_policy(d, f, m, x[0].tolist())
    (folder / "agent.tasm").write_text(program, encoding="utf8", newline="\n")
    (folder / "agent.trm").write_bytes(rom.dumps(assemble(program)))
    f.rules().save(folder / "policy.json")
    return program


def rule_checks():
    a = truth_check(Knowledge.load(ROOT / "knowledge/parcel.json"))
    b = truth_check(parcel())
    raw = np.array(TRUTH)
    y = np.array(list(map(completions, TRUTH)))
    if not (np.array_equal(tri_formula(raw), y) and np.array_equal(two_rail(raw), y)):
        raise AssertionError("ternary formula and two-bit encoding disagree")
    c = truth_check(Knowledge.load(ROOT / "knowledge/review.json"))
    return dict(sources=a, formula=b, signed=c, completions=27, errors=0)


def verify_policy(f):
    states = f.states()
    graph = f.rules()
    compiled = graph.compile()
    vms = [compiled.machine(), compiled.machine(binary=True, packed=True), compiled.machine(exact=True)]
    tested = 0
    for i, gate, accepted in itertools.product(range(len(states)), (-1, 0, 1), (0, 1)):
        values = {symbol(i): accepted, "enabled": gate}
        observed = graph.infer(values)
        expect = min(gate, int(states[i]) if accepted else 0)
        if observed["value"] != expect:
            raise AssertionError((i, gate, accepted))
        memory = {a: values.get(k, 0) for (k, s), a in compiled.inputs.items()}
        for v in vms:
            if v.reset(memory).run().out != [expect]:
                raise AssertionError(("TASM rule", i, gate, accepted))
        tested += 1
    return tested


def pipeline(folder=ROOT / "results/mind", bank=ROOT / "models/mind", *, exact=True, count=None):
    folder = Path(folder)
    m, d, f = demo(folder, bank)
    x, y = load_split("tes")
    x = x[:count]
    program = lower_policy(d, f, m, x[0].tolist())
    p = assemble(program)
    image = rom.dumps(p)
    if image != (folder / "agent.trm").read_bytes():
        raise AssertionError("stale ROM")
    vms = {"fast": VM(p), "int64": VM(assemble(program, binary=True))}
    if exact:
        vms["exact"] = VM(rom.loads(image), exact=True)
    index, _, ok = d.encode(m, x)
    decision = np.where(ok, f.states()[index], 0)
    rules = verify_policy(f)
    with np.load(folder / "rows" / "101-t3.npz") as raw:
        if not np.array_equal(index, raw["near"][:count]) or not np.array_equal(
            ok, raw["accepted"][:count]
        ):
            raise AssertionError("retrieval changed")
        if not np.array_equal(
            np.where(abs(raw["guarded_128"][:count]) > 1 / 3, np.sign(raw["guarded_128"][:count]), 0),
            decision,
        ):
            raise AssertionError("decision policy drift")
    ref = hidden(m, x)
    start, width = compile_model(m).regions[-2]
    for row, pixels in enumerate(x.tolist()):
        expected = [int(index[row]) + 1, int(ok[row]), int(decision[row])]
        outcome = grounded(d, f, m, pixels)
        if outcome["knowledge"].infer()["value"] != expected[-1]:
            raise AssertionError(("KB", row))
        for name, v in vms.items():
            v.reset(dict(enumerate(pixels))).run()
            if v.out != expected or v.sticky or v.mem[start : start + width] != ref[row].tolist():
                raise AssertionError((row, name, v.out, expected))
        if (row + 1) % 200 == 0:
            print("pipeline", row + 1, flush=True)
    return dict(
        samples=len(x),
        instructions=len(p.code),
        engines=list(vms),
        rule_cases=rules,
        hidden_values=len(x) * 32,
        outputs=len(x) * 3,
        errors=0,
    )


def score_check(score, gold, tie, novel, record):
    """Independent path. Stable two-pass sort, no use of the experiment metric helpers."""
    if score.shape != gold.shape or not np.isfinite(score).all() or np.any(abs(score) > 1.00001):
        raise AssertionError("invalid score vector")
    right = (score >= 0) == (gold == 1)
    order = np.argsort(tie)
    order = order[np.argsort(-abs(score[order]), kind="stable")]
    fixed = np.zeros(len(gold), bool)
    fixed[order[: round(len(gold) * 0.8)]] = True

    def close(a, b):
        if abs(a - b) > 1e-12:
            raise AssertionError(("reconstructed accuracy or utility", a, b))

    for name, m in (("accuracy", np.ones_like(right)), ("novel", novel), ("old", ~novel)):
        close(record[name], right[m].sum() / m.sum())
    for name, m in (("fixed", fixed), ("natural", abs(score) > 1 / 3)):
        wrong = int((m & ~right).sum())
        hit = int(m.sum()) - wrong
        r = record[name]
        if (r["correct"], r["wrong"], r["defer"]) != (hit, wrong, len(m) - hit - wrong):
            raise AssertionError(("inconsistent counts", name, hit, wrong))
        close(r["utility"], (hit - 2 * wrong) / len(m))


def review(folder=ROOT / "results/mind", bank=ROOT / "models/mind"):
    """Re-derive labels, pairings, rule truth, primary predictions and metrics."""
    from tritlab.train import Kernel

    from .online import active_symbols, outcome, positive_classes, uniform_order
    from .protocol import ENCODERS, SEEDS, splits
    from .reason import observed, scenarios
    from .study import summarize
    from .supplement import aggregate
    from .symbols import discover, expand, model_id

    folder, bank = Path(folder), Path(bank)
    pairs = list(itertools.product(SEEDS, ENCODERS))
    runs = read(folder / "study.json")["runs"]
    extra = read(folder / "additional.json")
    for records in (runs, extra):
        if [(r["seed"], r["kind"]) for r in records] != pairs:
            raise AssertionError("paired runs missing")
    if read(folder / "summary.json") != summarize(runs) or read(
        folder / "supplement.json"
    ) != aggregate(extra, runs):
        raise AssertionError("inconsistent means or paired intervals")
    if read(bank / "split.json") != {k: v.tolist() for k, v in splits()[0].items()}:
        raise AssertionError("training split drift")
    x, y, _ = transfer_data()
    tx, ty = load_split("tes")
    cnt = 0
    trials = 0

    def same(a, b):
        if not np.array_equal(a, b):
            raise AssertionError(("audit mismatch", seed, kind))

    for (seed, kind), r, e in zip(pairs, runs, extra, strict=True):
        name = f"{seed}-{kind}"
        model = Model.read(bank / (name + ".tln"))
        fn = Kernel(model)
        h = hidden(model, x)
        th, logits = fn(tx, True)[-2:]
        first = discover(h[:480], model_id(model))
        book = expand(first, h[:480], h[480:])
        if r["positives"] != positive_classes(seed):
            raise AssertionError("unpaired feedback")
        target = outcome(ty, seed)
        with (
            np.load(folder / "rows" / (name + ".npz"), allow_pickle=False) as a,
            np.load(folder / "extra" / (name + ".npz"), allow_pickle=False) as b,
        ):
            same(logits.argmax(1), a["digit"])
            i, mask, truth, held, raw = scenarios(ty, seed, training=False)
            same(a["logic_credential_ids"], i)
            same(a["logic_presence"], mask)
            same(a["logic_target"], truth)
            same(a["logic_holdout"], held)
            atoms = observed(i, a["digit"], mask)
            same(a["logic_observed"], atoms)
            same(a["logic_bits"], a["logic_rules"])
            same(a["logic_bits"], two_rail(atoms))
            same(tri_formula(raw), truth)
            for method, parts in r["reasoning"].items():
                guess = a["logic_" + method]
                for k, m in (("all", np.ones_like(held)), ("seen", ~held), ("held", held)):
                    cm = np.bincount((truth[m] + 1) * 3 + guess[m] + 1, minlength=9).reshape(3, 3)
                    same(cm, parts[k]["confusion"])
                    same(cm.trace() / m.sum(), parts[k]["accuracy"])
            same((b["induced"][held] == truth[held]).mean(), e["induction"]["held"]["accuracy"])
            idx = book.recognize(h)[0]
            ti, _, valid = book.recognize(th)
            same(a["near"], ti)
            same(a["accepted"], valid)
            same(a["train_idx"], idx)
            same(a["before"], first.recognize(th)[0])
            same(a["target"], target)
            same(a["feedback"], outcome(y, seed))
            order = uniform_order(len(x), seed)
            same(a["query_order"], order[:512])
            same(a["symbol_queue"], active_symbols(idx, order)[:512])
            for k in ("head_queue", "query_order", "symbol_queue"):
                queue = a[k]
                if len(set(queue)) != 512 or min(queue) < 0 or max(queue) >= len(h):
                    raise AssertionError("invalid feedback sequence")
            tie = np.random.default_rng(95000 + seed).permutation(len(ty))
            same(a["tie"], tie)
            for budget in (32, 128, 512):
                for group, method in (("query_order", "symbols"), ("symbol_queue", "query_symbols")):
                    chosen = a[group][:budget]
                    tally = np.bincount(
                        idx[chosen], weights=a["feedback"][chosen], minlength=len(book.vectors)
                    )
                    total = np.bincount(idx[chosen], minlength=len(book.vectors))
                    score = tally[ti] / (2 + total[ti])
                    same(score, a[f"{method}_{budget}"])
                    if method == "symbols":
                        same(np.where(valid, score, 0), a[f"guarded_{budget}"])
                for head, result in r["learning"][str(budget)].items():
                    score_check(a[f"{head}_{budget}"], target, tie, ty >= 8, result)
                    cnt += 1
            for head, result in e["outcomes"].items():
                score_check(b[head], target, tie, ty >= 8, result)
                cnt += 1
            trials += len(truth)
    return dict(
        models=len(pairs),
        reasoning_scenarios=trials,
        verified_score_vectors=cnt,
        verified_scores=cnt * len(ty),
        logic_disagreements=0,
        errors=0,
    )
