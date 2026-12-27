"""TLKB4. Acyclic, source-aware, three-valued rule inference with auditable retraction."""

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from tritlab.numeric import check_trit

NAME = re.compile(r"[\w.-]{1,64}", re.UNICODE)
OPS = ("all", "any", "not")


def label(s):
    if not isinstance(s, str) or not NAME.fullmatch(s):
        raise ValueError(f"invalid identifier {s!r}")
    return s


def expression(e, depth=0):
    """Return referenced names; reject invalid trees before evaluation."""
    if depth > 32:
        raise ValueError("expression depth exceeds 32")
    if isinstance(e, str):
        return {label(e)}
    if not isinstance(e, dict) or len(e) != 1:
        raise ValueError("one operation expected")
    op, node = next(iter(e.items()))
    if op == "not":
        return expression(node, depth + 1)
    if op not in ("all", "any") or not isinstance(node, list) or not 1 <= len(node) <= 256:
        raise ValueError("all / any require a nonempty list of at most 256 inputs")
    return set().union(*(expression(arg, depth + 1) for arg in node))


def evaluate(e, values):
    if isinstance(e, str):
        return values[e]
    op, node = next(iter(e.items()))
    if op == "not":
        return -evaluate(node, values)
    return (min if op == "all" else max)(evaluate(a, values) for a in node)


def compile_order(inputs, rules):
    deps = {k: set() for k in inputs}
    for r in rules:
        deps.setdefault(r["head"], set()).update(expression(r["expr"]))
    unknown = set().union(*deps.values()) - set(deps)
    if unknown:
        raise ValueError(f"undeclared symbols {sorted(unknown)}")
    order = []
    while deps:
        ready = [k for k, d in deps.items() if not d]
        if not ready:
            raise ValueError("cyclic rule graph: " + ", ".join(sorted(deps)))
        order.extend(ready)
        for k in ready:
            del deps[k]
        for d in deps.values():
            d.difference_update(ready)
    return order


def merge(values):
    """Contradictory support is flagged in metadata and projects to unknown."""
    pos, neg = 1 in values, -1 in values
    return int(pos) - int(neg), bool(pos and neg)


@dataclass(frozen=True)
class Compiled:
    source: str
    inputs: dict
    locations: dict
    conflicts: dict
    goal: str

    def machine(self, binary=False, **options):
        from tritlab.asm import assemble
        from tritlab.vm import VM

        return VM(assemble(self.source, binary=binary), **options)


class Knowledge:
    """Each rule either defines its head or contributes a signed implication.

    A definition copies all three values. A signed implication fires only when
    its guard is true. All active evidence is merged simultaneously per symbol.
    """

    def __init__(self, inputs, rules, goal, *, observations=(), revision=0):
        if not isinstance(inputs, (tuple, list)) or not isinstance(rules, (tuple, list)):
            raise ValueError("inputs and rules must be lists")
        names = tuple(label(k) for k in inputs)
        if len(names) != len(set(names)) or not names or len(names) > 512 or len(rules) > 512:
            raise ValueError("invalid or duplicate inputs, or too many rules")
        self.inputs = names
        self._rules = deepcopy(list(rules))
        self.goal = label(goal)
        ids = set()
        self.by_head = {}
        for r in self._rules:
            if not isinstance(r, dict) or set(r) not in (
                {"id", "head", "expr"},
                {"id", "head", "expr", "then"},
            ):
                raise ValueError("rule requires id, head, expr and optional then")
            if label(r["id"]) in ids or label(r["head"]) in self.inputs:
                raise ValueError("duplicate rule or input reused as derived symbol")
            if "then" in r and not check_trit(r["then"]):
                raise ValueError("implication conclusion must be signed")
            ids.add(r["id"])
            self.by_head.setdefault(r["head"], []).append(r)
        self.order = compile_order(self.inputs, self._rules)
        if self.goal not in self.order:
            raise ValueError("goal not declared")
        if type(revision) is not int or revision < 0:
            raise ValueError("invalid revision")
        self.revision = revision
        self.facts = {k: {} for k in self.inputs}
        if not isinstance(observations, (list, tuple)):
            raise ValueError("expected observation list")
        for item in observations:
            if not isinstance(item, dict) or set(item) != {"name", "source", "value"}:
                raise ValueError("observation needs name, source and value")
            k, s = label(item["name"]), label(item["source"])
            if k not in self.facts or s in self.facts[k]:
                raise ValueError("unknown input or duplicate observation")
            self.facts[k][s] = check_trit(item["value"])

    @property
    def rules(self):
        return deepcopy(self._rules)

    def observe(self, name, source, value):
        """Atomic upsert. One active observation per (name, source)."""
        label(name)
        label(source)
        check_trit(value)
        if name not in self.facts:
            raise ValueError("only inputs accept observations")
        if self.facts[name].get(source) != value:
            self.facts[name][source] = value
            self.revision += 1
        return self

    def retract(self, name, source):
        label(name)
        label(source)
        if name not in self.facts:
            raise ValueError("undeclared input")
        if source in self.facts[name]:
            del self.facts[name][source]
            self.revision += 1
        return self

    def to_dict(self):
        return dict(
            format="TLKB4",
            inputs=list(self.inputs),
            goal=self.goal,
            rules=self.rules,
            observations=[
                dict(name=k, source=s, value=v)
                for k in self.inputs
                for s, v in sorted(self.facts[k].items())
            ],
            revision=self.revision,
        )

    @classmethod
    def from_dict(cls, doc):
        if (
            not isinstance(doc, dict)
            or doc.get("format") != "TLKB4"
            or set(doc) - {"format", "inputs", "goal", "rules", "observations", "revision"}
            or not {"inputs", "goal", "rules"} <= set(doc)
        ):
            raise ValueError("expected TLKB4 document")
        return cls(**{k: v for k, v in doc.items() if k != "format"})

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        tmp.replace(path)

    def infer(self, override=None):
        """Override replaces a whole input for a counterfactual, without mutating facts."""
        if override is None:
            override = {}
        if not isinstance(override, dict) or set(override) - set(self.inputs):
            raise ValueError("override must target declared input")
        values, proof = {}, {}
        conflicts = []
        for k in self.order:
            reasons = []
            if k in self.facts:
                pairs = (
                    [("intervention", check_trit(override[k]))]
                    if k in override
                    else sorted(self.facts[k].items())
                )
                reasons = [dict(source=s, value=v) for s, v in pairs]
            else:
                for r in self.by_head[k]:
                    guard = evaluate(r["expr"], values)
                    v = guard if "then" not in r else (r["then"] if guard == 1 else 0)
                    reasons.append(
                        dict(rule=r["id"], guard=guard, value=v, depends=sorted(expression(r["expr"])))
                    )
            v, clash = merge([item["value"] for item in reasons])
            values[k] = v
            if clash:
                conflicts.append(k)
            state = (
                "conflict"
                if clash
                else "supported"
                if v > 0
                else "refuted"
                if v < 0
                else "unknown"
                if reasons
                else "missing"
            )
            proof[k] = dict(value=v, state=state, reasons=reasons)
        return dict(
            goal=self.goal,
            value=values[self.goal],
            revision=self.revision,
            values=values,
            conflicts=conflicts,
            proof=proof,
        )

    def explain(self, goal=None):
        goal = goal or self.goal
        if goal not in self.order:
            raise ValueError("unknown goal")
        trace = self.infer()["proof"]
        seen = {goal}
        for name in reversed(self.order):
            if name in seen:
                for detail in trace[name]["reasons"]:
                    seen.update(detail.get("depends", ()))
        return {k: trace[k] for k in self.order if k in seen}

    def alternatives(self):
        result = self.infer()
        return [
            dict(name=k, value=v, outcome=q)
            for k in self.inputs
            for v in (-1, 0, 1)
            if v != result["values"][k] and (q := self.infer({k: v})["value"]) != result["value"]
        ]

    def compile(self):
        """Lower facts, conflict resolution, guard firing and formulas to TASM 0.2."""
        data, ops, loc, clashes, inputs = [], [], {}, {}, {}

        def cell(value=0):
            i = len(data)
            data.append(value)
            return i

        def store(op, left, right=None):
            address = cell()
            ops.append(f"LD R0, {left}")
            if right is None:
                ops.append(f"{op} R2, R0")
            else:
                ops.extend([f"LD R1, {right}", f"{op} R2, R0, R1"])
            ops.append(f"ST R2, {address}")
            return address

        def lower(e):
            if isinstance(e, str):
                return loc[e]
            op, node = next(iter(e.items()))
            if op == "not":
                return store("NOT", lower(node))
            a = lower(node[0])
            for child in node[1:]:
                a = store("AND" if op == "all" else "OR", a, lower(child))
            return a

        zero = cell()
        for k in self.order:
            ops.append("; " + k)
            votes = []
            if k in self.facts:
                for s, v in sorted(self.facts[k].items()) or [("missing", 0)]:
                    address = cell(v)
                    inputs[(k, s)] = address
                    # Even a single injected value must be a trit.
                    ops.extend([f"LD R0, {address}", "KNOWN R1, R0"])
                    votes.append(address)
            else:
                for r in self.by_head[k]:
                    a = lower(r["expr"])
                    if "then" in r:
                        a = store("MAX", zero, a)
                        if r["then"] < 0:
                            a = store("NEG", a)
                    votes.append(a)
            if len(votes) == 1:
                loc[k] = votes[0]
                clashes[k] = zero
            else:
                hi = lo = zero
                for vote in votes:
                    hi = store("MAX", hi, vote)
                    lo = store("MIN", lo, vote)
                loc[k] = store("ADD", hi, lo)
                clashes[k] = store("MIN", hi, store("NEG", lo))
        ops.extend([f"LD R8, {loc[self.goal]}", "OUT R8", "HALT"])
        width = 9 if max(len(ops), len(data)) <= 9841 else 18
        header = [f".width {width}", f".ram {len(data)}", ".overflow trap"]
        header.extend(f".word {i} {x}" for i, x in enumerate(data) if x)
        return Compiled("\n".join([*header, *ops]) + "\n", inputs, loc, clashes, self.goal)


def parcel():
    return Knowledge(
        ["credential", "seal", "override"],
        [
            dict(id="R1", head="regular", expr={"all": ["credential", "seal"]}),
            dict(id="R2", head="release", expr={"any": ["regular", "override"]}),
        ],
        "release",
    )


def truth_check(kb, max_rows=10000):
    """Sweep every trit combination of source slots, including contradictions."""
    machine = kb.compile()
    if 3 ** len(machine.inputs) > max_rows:
        raise ValueError("truth table exceeds budget")
    engines = [
        machine.machine(),
        machine.machine(binary=True, packed=True),
        machine.machine(exact=True),
    ]
    probe = Knowledge.from_dict(kb.to_dict())
    checked = 0
    for values in product((-1, 0, 1), repeat=len(machine.inputs)):
        for (k, s), v in zip(machine.inputs, values, strict=True):
            probe.observe(k, s, v)
        expected = probe.infer()
        for vm in engines:
            vm.reset(dict(zip(machine.inputs.values(), values, strict=True))).run()
            if vm.out != [expected["value"]]:
                raise AssertionError((values, vm.out, expected["value"]))
            for name, i in machine.locations.items():
                if vm.mem[i] != expected["values"][name] or vm.mem[machine.conflicts[name]] != int(
                    name in expected["conflicts"]
                ):
                    raise AssertionError((values, name))
        checked += 1
    return dict(rows=checked, engines=3, nodes=len(machine.locations), mismatches=0)
