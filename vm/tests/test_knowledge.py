"""Semantics and adversarial edge cases for TLKB4, stdlib only."""

import itertools
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mind.knowledge import Knowledge, parcel, truth_check
from tritlab.vm import Fault

ROOT = Path(__file__).resolve().parents[1]


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.kb = Knowledge.load(ROOT / "knowledge/parcel.json")

    def test_conflict_missing_and_unknown_are_distinct(self):
        kb = self.kb
        self.assertEqual(kb.infer()["conflicts"], ["seal"])
        self.assertEqual(kb.infer()["value"], 0)
        self.assertEqual(kb.infer()["proof"]["seal"]["state"], "conflict")
        kb.retract("seal", "audit")
        self.assertEqual(kb.infer()["value"], 1)
        kb.retract("seal", "camera")
        self.assertEqual(kb.infer()["proof"]["seal"]["state"], "missing")
        kb.observe("seal", "camera", 0)
        self.assertEqual(kb.infer()["proof"]["seal"]["state"], "unknown")
        self.assertEqual(kb.revision, 3)

    def test_retract_and_revise(self):
        kb = self.kb
        kb.observe("seal", "audit", -1).retract("seal", "none")
        self.assertEqual(kb.revision, 0)
        kb.observe("seal", "audit", 1)
        self.assertEqual(kb.revision, 1)
        self.assertEqual(kb.infer()["value"], 1)
        kb.observe("seal", "audit", -1)
        self.assertEqual(kb.infer()["value"], 0)
        kb.observe("override", "desk", 1)
        self.assertEqual(kb.infer()["value"], 1)
        self.assertEqual(kb.infer()["conflicts"], ["seal"])

    def test_intervention_does_not_mutate(self):
        before = self.kb.to_dict()
        self.assertEqual(self.kb.infer({"seal": -1})["value"], -1)
        self.assertEqual(len(self.kb.alternatives()), 4)
        self.assertEqual(self.kb.to_dict(), before)
        self.assertRaises(ValueError, self.kb.infer, {"release": 1})
        self.assertIn("credential", self.kb.explain())
        self.assertNotIn("override", self.kb.explain("regular"))

    def test_signed_implication(self):
        k = Knowledge.load(ROOT / "knowledge/review.json")
        self.assertEqual(k.infer()["conflicts"], ["review"])
        k.retract("waiver", "human")
        self.assertEqual(k.infer()["value"], -1)
        self.assertEqual(k.infer({"hazard": 0})["value"], 0)
        self.assertEqual(k.infer({"hazard": -1})["value"], 1)
        self.assertEqual(k.infer({"badge": -1, "hazard": 0})["value"], -1)

    def test_topological_order_and_reference_integrity(self):
        k = Knowledge(self.kb.inputs, self.kb.rules[::-1], "release")
        self.assertLess(k.order.index("regular"), k.order.index("release"))
        self.assertRaises(ValueError, Knowledge, ["x"], [dict(id="a", head="y", expr="z")], "y")
        self.assertRaises(
            ValueError,
            Knowledge,
            ["x"],
            [dict(id="a", head="y", expr="z"), dict(id="b", head="z", expr="y")],
            "y",
        )
        self.assertRaises(ValueError, Knowledge, ["x"], [dict(id="a", head="y", expr="y")], "y")
        self.assertRaises(ValueError, Knowledge, ["x", "x"], [], "x")
        self.assertRaises(ValueError, Knowledge, ["x"], [], "bad")

    def test_reject_bad_documents(self):
        doc = self.kb.to_dict()
        for bad in (
            {**doc, "extra": 2},
            {**doc, "revision": True},
            {**doc, "format": "TLKB5"},
            {**doc, "observations": doc["observations"] * 2},
            [],
            {},
            None,
        ):
            self.assertRaises(ValueError, Knowledge.from_dict, bad)
        for e in (
            {},
            {"all": []},
            {"any": "x"},
            {"or": ["x"]},
            {"not": 1},
            {"not": "x", "any": ["x"]},
            3,
        ):
            self.assertRaises(ValueError, Knowledge, ["x"], [dict(id="a", head="y", expr=e)], "y")
        for v in [True, False, "1", 2, -2, None, 1.0]:
            self.assertRaises(ValueError, self.kb.observe, "seal", "audit", v)
            self.assertRaises(ValueError, self.kb.infer, {"seal": v})
        self.assertRaises(ValueError, self.kb.observe, "release", "sensor", 1)
        self.assertEqual(self.kb.to_dict(), doc)

    def test_tasm_sweeps(self):
        for kb, n in [
            (self.kb, 81),
            (parcel(), 27),
            (Knowledge.load(ROOT / "knowledge/review.json"), 27),
        ]:
            result = truth_check(kb)
            self.assertEqual((result["rows"], result["engines"], result["mismatches"]), (n, 3, 0))
        self.assertRaises(ValueError, truth_check, self.kb, 80)

    def test_multiple_sources(self):
        kb = Knowledge(["p"], [], "p")
        for source, value in zip(["a", "b", "c"], [1, 0, -1], strict=True):
            kb.observe("p", source, value)
        self.assertEqual(truth_check(kb)["rows"], 27)
        self.assertEqual(kb.infer()["conflicts"], ["p"])
        self.assertEqual(kb.retract("p", "c").infer()["value"], 1)

    def test_truth_by_completions(self):
        kb = parcel()
        for a, b, c in itertools.product([-1, 0, 1], repeat=3):
            states = itertools.product(*[[-1, 1] if v == 0 else [v] for v in (a, b, c)])
            truth = {1 if ((i > 0 and j > 0) or k > 0) else -1 for i, j, k in states}
            target = 0 if len(truth) > 1 else truth.pop()
            self.assertEqual(kb.infer(dict(credential=a, seal=b, override=c))["value"], target)
        # Strong Kleene evaluation does not reduce p OR NOT p to a tautology at unknown p.
        kb = Knowledge(["p"], [dict(id="r", head="q", expr={"any": ["p", {"not": "p"}]})], "q")
        self.assertEqual(kb.infer()["value"], 0)

    def test_signed_definition_and_clashes(self):
        graph = Knowledge(
            ["a", "b"],
            [
                dict(id="yes", head="p", expr="a"),
                dict(id="no", head="p", expr="b", then=-1),
                dict(id="res", head="q", expr={"not": {"any": ["p", {"not": "b"}]}}),
            ],
            "q",
        )
        self.assertEqual(truth_check(graph)["rows"], 9)
        self.assertRaises(ValueError, Knowledge, ["x"], [dict(id="r", head="z", expr="x", then=0)], "z")

    def test_reject_invalid_injected_value(self):
        kb = Knowledge(["x"], [], "x")
        c = kb.compile()
        self.assertRaises(Fault, c.machine().reset({c.inputs["x", "missing"]: 2}).run)

    def test_persistence(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "new" / "证据.json"
            self.kb.observe("seal", "复核二", 1).save(path)
            self.assertEqual(Knowledge.load(path).to_dict(), self.kb.to_dict())
            self.kb.retract("seal", "audit").save(path)
            self.assertEqual(Knowledge.load(path).infer(), self.kb.infer())

    def test_cli_reason_without_numpy(self):
        with TemporaryDirectory() as d:
            kb = Path(d) / "new.json"
            code = Path(d) / "review.tasm"
            p = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    str(ROOT / "run.py"),
                    "reason",
                    "--retract",
                    "seal:audit",
                    "--what-if",
                    "override=0",
                    "--what-if",
                    "credential=-1",
                    "--save",
                    str(kb),
                    "--asm",
                    str(code),
                ],
                capture_output=True,
                check=True,
                timeout=30,
            )
            self.assertEqual(json.loads(p.stdout)["what_if"]["value"], 0)
            self.assertEqual(Knowledge.load(kb).infer()["value"], 1)
            self.assertIn("HALT", code.read_text())
