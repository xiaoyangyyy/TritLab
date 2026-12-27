"""Export integer variants for both tasks. Compare trace, policy and raw study rows."""

import argparse
import json
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check(complete=False, offset=True):
    import numpy as np

    from mind.domains import har, path_for
    from mind.protocol import SEEDS
    from mind.session import create
    from mind.symbols import grounded, lower_policy
    from tritlab import rom
    from tritlab.asm import assemble
    from tritlab.network import Model, compile_model
    from tritlab.train import load_split
    from tritlab.vm import VM

    data = {"digits": load_split("tes")[0], "har": har()[-1][0]}
    engines = {"fast": 0, "int64": 0, "exact": 0}
    files = 0
    for dataset in ["digits", "har", "har-offset"] if offset else ["digits", "har"]:
        domain = "digits" if dataset == "digits" else "har"
        x = data[domain]
        for seed in SEEDS:
            for kind in ("t3", "t3a3"):
                name = f"{seed}-{kind}"
                if dataset == "har-offset":
                    path = ROOT / "models/offset" / (name + ".tln")
                    record = ROOT / "results/offset/rows" / (name + ".npz")
                else:
                    path = path_for(kind, seed, domain, ROOT / "models/domain", ROOT / "models/mind")
                    record = ROOT / "results/domain" / domain / (name + ".npz")
                model = Model.read(path)
                session = create(model, seed, 128, dataset=dataset)
                d, f = session.book, session.feedback
                with np.load(record) as raw:
                    idx, ok, guarded = raw["near"], raw["accepted"], raw["guarded"]
                table = f.states()
                selected = np.unique(np.linspace(0, len(x) - 1, 7, dtype=int)).tolist()
                for mask in (ok, ~ok, guarded > 1 / 3, guarded < -1 / 3):
                    if mask.any():
                        selected.append(int(np.flatnonzero(mask)[0]))
                rows = sorted(set(selected))
                src = lower_policy(d, f, model)
                a = assemble(src)
                loaded = rom.loads(rom.dumps(a))
                vms = {
                    "fast": VM(a),
                    "int64": VM(assemble(src, binary=True)),
                    "exact": VM(loaded, exact=True),
                }
                begin, n = compile_model(model).regions[-2]
                for j in rows:
                    px = x[j].tolist()
                    answer = int(table[idx[j]]) if ok[j] else 0
                    out = [int(idx[j]) + 1, int(ok[j]), answer]
                    expected = model.integer_trace(px)[-2]
                    kb = grounded(d, f, model, px)["knowledge"]
                    if (
                        kb.infer()["value"] != answer
                        or int(np.sign(guarded[j]) if abs(guarded[j]) > 1 / 3 else 0) != answer
                    ):
                        raise AssertionError((name, j, answer))
                    for k, vm in vms.items():
                        if k == "exact" and not complete and (j != 0 or seed not in (101, 110, 120)):
                            continue
                        vm.reset(dict(enumerate(px))).run()
                        if vm.out != out or vm.mem[begin : begin + n] != expected or vm.sticky:
                            raise AssertionError((name, j, k, out, vm.out))
                        engines[k] += 1
                files += 1
            print(dataset, seed, engines, flush=True)
    return dict(programs=files, executions=engines, exact_all_selected=complete, errors=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--full", action="store_true", help="run every selected row through the digit-level engine"
    )
    p.add_argument("--base-only", action="store_true", help="omit the post-hoc input offset comparison")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    body = json.dumps(check(args.full, not args.base_only), indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(body + "\n", encoding="utf8", newline="\n")
    print(body)
