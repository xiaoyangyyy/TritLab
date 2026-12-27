"""Differential CPU tests. The Node runner uses the offline browser's own engine."""

import hashlib
import itertools
import json
import random
import subprocess
from collections import Counter
from pathlib import Path

from . import rom
from .asm import ISA, assemble
from .numeric import Format, add_exact, encode, limit, mul_exact
from .vm import VM, Fault

ROOT = Path(__file__).resolve().parents[1]


def digest(x):
    return hashlib.sha256(json.dumps(x, separators=(",", ":")).encode("ascii")).hexdigest()


def numcheck(full=True):
    rng = random.Random(6161)
    n = 6 if full else 3
    w = limit(n)
    pairs = 0
    for a, b in itertools.product(range(-w, w + 1), repeat=2):
        x = add_exact(a, b, n)
        if x != a + b:
            raise AssertionError((a, b, x))
        pairs += 1
    count = 0
    for n in (3, 6, 9, 18, 27):
        w = limit(n)
        for _i in range(20000 if full else 200):
            a, b = (rng.randint(-w, w) for _ in range(2))
            x = add_exact(a, b, n)
            y = mul_exact(a, b, n)
            if (x, y) != (a + b, a * b):
                raise AssertionError((n, a, b, x, y))
            for z in (x, y):
                val, flag = Format(3, n).narrow(z)
                if not (
                    -w <= val <= w and (val - z) % (2 * w + 1) == 0 and flag == int(z > w) - int(z < -w)
                ):
                    raise AssertionError((n, a, b, z, val, flag))
            count += 1
    return dict(
        exhaustive_width=6 if full else 3,
        exhaustive_pairs=pairs,
        random_add_multiply_pairs=count,
        failures=0,
    )


def sample_cases(n):
    rng = random.Random(719)
    for file in sorted((ROOT / "examples").glob("*.tasm")):
        for base in (2, 3):
            for v in (-1, 0, 1) if file.stem == "decision" else (None,):
                yield file.read_text(encoding="utf8"), base, ({0: v} if v is not None else {})
    cases = [
        "LI R0 1\nPUSH R0\nPOP R2\nCALL 5\nHALT\nRET",
        "LI R0 1\nLI R1 9\nSTX R1 R0\nLDX R2 R0\nASSERT R2 9\nHALT",
        "LI R0 9841\nADDI R0 R0 1\nBOV 4\nNOP\nCLV\nHALT",
        "LI R0 3\nSETACC R0\nACT R3 1 2 9\nHALT",
        ".array 0 9 7 -8 -1 1 1\nDOT 0 3 3\nBIAS 1\nACC R0\nARGMAX R1 0 6\nHALT",
        ".width 27\nLI R1 3812798742493\nMAC R1 R1\nMAC R1 R1\nMAC R1 R1\nACC R2\nHALT",
        ".width 18\nLI R0 193710244\nNEG R1 R0\nMUL R2 R0 R1\nHALT",
        "NOT R0 R1\nLI R0 2\nAND R0 R0 R0\nHALT",
        "DIV R0 R1 R2",
        "RET",
        "POP R1",
        "LDX R0 R1\nNOP",
        "CALL 0",
        "ASSERT R0 1",
        "LI R1 -1\nSTX R0 R1",
        "LI R1 -1\nLDX R0 R1",
        ".word 0 8\nTDOT 0 0 1\nHALT",
        ".overflow trap\nLI R0 9841\nMUL R0 R0 R0\nHALT",
    ]
    for src in cases:
        for base in (2, 3):
            yield src, base, {}
    for x, y in itertools.product((-1, 0, 1), repeat=2):
        yield (
            (
                f"li r0 {x}\nli r1 {y}\nAND R2 R0 R1\nOR R3 R0 R1\nNOT R4 R1\n"
                "CONS R5 R0 R1\nKNOWN R6 R1\nHALT"
            ),
            3,
            {},
        )
    for op in ("BEQ", "BGT", "BLT", "JZ R0", "JNZ R0", "JN R0", "JP R0"):
        for x in (-1, 0, 1):
            yield f"LI R0 {x}\n{op} 3\nNOP\nHALT", 3, {}
    for _i in range(n):
        base = rng.choice((2, 3, 3))
        width = rng.choice((6, 9, 9, 18, 27))
        lim = limit(width)
        mode = rng.choice(("wrap", "sat", "trap"))
        seq = [f".width {width}", f".overflow {mode}"]
        for j in range(5):
            v = rng.choice([-lim, 0, lim, 1, -1, rng.randint(-lim, lim)])
            seq.append(f"LI R{j} {v}")
        for _ in range(rng.randint(10, 32)):
            op = rng.choice(
                (
                    "ADD",
                    "SUB",
                    "MUL",
                    "MIN",
                    "MAX",
                    "DIV",
                    "MOD",
                    "ADDI",
                    "SHL",
                    "SHR",
                    "FMUL",
                    "ABS",
                    "NEG",
                    "SIGN",
                    "MOV",
                    "MAC",
                    "SETACC",
                    "ACC",
                    "CLR",
                    "CLV",
                    "CMP",
                    "ST",
                    "LD",
                    "OUT",
                    "NOP",
                    "ACT",
                )
            )
            args = []
            for k in ISA[op]:
                if k == "R":
                    arg = f"R{rng.randrange(7)}"
                elif k == "A":
                    arg = str(rng.randrange(30))
                elif k == "V":
                    arg = str(rng.randint(-lim, lim))
                elif k == "F":
                    arg = str(rng.randrange(width + 1))
                else:
                    arg = str(rng.randint(1, min(1000, lim)))
                args.append(arg)
            seq.append(op + " " + " ".join(args))
        yield "\n".join(seq + ["HALT"]), base, {}


def safe(v):
    if type(v) is int and abs(v) > 2**53 - 1:
        return str(v)
    if isinstance(v, (list, tuple)):
        return [safe(i) for i in v]
    return v


def trace(p, exact, inputs, counter):
    v = VM(p, exact=exact, history=25000).reset(inputs)
    orig = v.state(True)
    rows = []
    fault = False
    while not v.halted and v.steps < 25000:
        try:
            ins = v.step()
        except Fault:
            fault = True
            break
        counter[ins.op] += 1
        rows.append(
            safe(
                [
                    v.pc,
                    v.r,
                    v.s,
                    v.ov,
                    v.sticky,
                    v.acc,
                    v.steps,
                    v.halted,
                    v.out,
                    v.stack,
                    v.calls,
                    v.last_store,
                ]
            )
        )
    if not (v.halted or fault):
        raise AssertionError("case exceeded trace budget")
    result = digest([rows, safe(v.mem.copy()), fault])
    while v.back():
        pass
    if orig != v.state(True):
        raise AssertionError("undo mismatch")
    return result, fault


def crosscheck(n=2500, models=True, node=True):
    rows = list(sample_cases(n))
    counter = Counter()
    expected = []
    exact = errors = 0
    for src, base, inputs in rows:
        p = assemble(src, binary=base == 2)
        a, err = trace(p, False, inputs, counter)
        if base == 3:
            b, err2 = trace(rom.loads(rom.dumps(p)), True, inputs, Counter())
            if b != a or err2 != err:
                raise AssertionError(("exact", src))
            exact += 1
        expected.append(a)
        errors += err
    if set(counter) != set(ISA):
        raise AssertionError(("untested operations", set(ISA) - set(counter)))
    names = []
    regions = {}
    samples = []
    references = {}
    if models and node:
        from .network import DEPLOY, Model, compile_model

        names = list(DEPLOY)
        with (ROOT / "data/optdigits.tes").open() as f:
            samples = [list(map(int, line.split(",")))[:64] for line in f]
        for k in names:
            model = Model.read(ROOT / "models" / f"{k}.tln")
            regions[k] = compile_model(model).regions
            refs = []
            for row in samples:
                parts = model.integer_trace(row)
                refs.append([*parts, parts[-1].index(max(parts[-1]))])
            references[k] = digest(refs)
    if node:
        req = json.dumps(dict(rows=rows, models=names, regions=regions, samples=samples))
        res = json.loads(
            subprocess.check_output(
                ["node", str(ROOT / "web/crosscheck.js"), str(ROOT)],
                input=req.encode("utf-8"),
                timeout=300,
            )
        )
        if res["programs"] != expected:
            for i, (a, b) in enumerate(zip(expected, res["programs"])):
                if a != b:
                    raise AssertionError(("JS trace at", i, rows[i], a, b))
            raise AssertionError("JS case count mismatch")
        if res["models"] != references:
            raise AssertionError("JS neural traces differ")
        if res["all9"] != digest([encode(i) for i in range(-9841, 9842)]):
            raise AssertionError("JS encoding differs")
    return dict(
        programs=len(rows),
        exact_rom=exact,
        expected_faults=errors,
        commits=sum(counter.values()),
        ops=len(counter),
        coverage=dict(counter),
        js=node,
        js_models=names,
        js_samples_per_model=len(samples),
        failures=0,
    )
