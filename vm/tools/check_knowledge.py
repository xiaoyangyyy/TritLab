"""Generate paired, acyclic rule documents and compare all node values and conflict flags."""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mind.knowledge import Knowledge, parcel, truth_check  # noqa: E402


def generate(rng):
    inputs = ["x" + str(i) for i in range(rng.randint(1, 5))]
    available = list(inputs)
    rules = []
    observations = []
    for k in inputs:
        for j in range(rng.randrange(4)):
            observations.append(dict(name=k, source=f"来源{j}", value=rng.choice([-1, 0, 1])))

    def formula(depth):
        if depth == 0 or rng.random() < 0.38:
            return rng.choice(available)
        op = rng.choice(["not", "all", "any"])
        return {
            op: formula(depth - 1)
            if op == "not"
            else [formula(depth - 1) for _ in range(rng.randint(1, 3))]
        }

    for j in range(1, rng.randrange(2, 9)):
        name = f"p{j}"
        for _ in range(rng.randint(1, 3)):
            r = dict(id=f"id{len(rules)}", expr=formula(3), head=name)
            if rng.random() < 0.58:
                r.update(then=rng.choice([-1, 1]))
            rules.append(r)
        available.append(name)
    rng.shuffle(rules)
    return Knowledge(inputs, rules, available[-1], observations=observations)


def review(n, node, seed=17004):
    if not 1 <= n <= 10000:
        raise ValueError("cases must be 1..10000")
    rng = random.Random(seed)
    docs = []
    gold = []
    nodes = clashes = changes = instructions = 0
    for _ in range(n):
        kb = generate(rng)
        state = kb.infer()
        nodes += len(kb.order)
        clashes += len(state["conflicts"])
        alt = [[q["name"], q["value"], q["outcome"]] for q in kb.alternatives()]
        changes += len(alt)
        code = kb.compile()
        for vm in (code.machine(), code.machine(binary=True, packed=True), code.machine(exact=True)):
            vm.run()
            instructions += vm.steps
            if vm.out != [state["value"]] or vm.sticky:
                raise AssertionError(kb.to_dict())
            for key, i in code.locations.items():
                if vm.mem[i] != state["values"][key] or vm.mem[code.conflicts[key]] != int(
                    key in state["conflicts"]
                ):
                    raise AssertionError((key, kb.to_dict()))
        docs.append(kb.to_dict())
        gold.append([state["value"], state["values"], state["conflicts"], alt])
    if node:
        check = subprocess.run(
            ["node", str(ROOT / "web/check_logic.js")],
            input=json.dumps(docs).encode(),
            stdout=subprocess.PIPE,
            check=True,
            timeout=300,
        )
        got = json.loads(check.stdout)
        if got != gold:
            for j, (a, b) in enumerate(zip(got, gold, strict=True)):
                if a != b:
                    raise AssertionError((j, docs[j], a, b))
            raise AssertionError("wrong number of graphs")
    return dict(
        truth={
            name: truth_check(kb)
            for name, kb in (
                ("formula", parcel()),
                ("parcel", Knowledge.load(ROOT / "knowledge/parcel.json")),
                ("review", Knowledge.load(ROOT / "knowledge/review.json")),
            )
        },
        random_graphs=n,
        seed=seed,
        python_engines=3,
        node_engines=2 if node else 0,
        nodes=nodes,
        conflicts=clashes,
        interventions=changes,
        python_instructions=instructions,
        errors=0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=int, default=50)
    p.add_argument("--node", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    body = json.dumps(review(a.cases, a.node), indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(body + "\n", encoding="utf8", newline="\n")
    print(body)
