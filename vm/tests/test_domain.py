"""Additional paired tasks, input transformation and exported agent consistency."""

import itertools
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None
if np is not None:
    from mind import diagnosis, domains, offset
    from mind.audit import read
    from mind.protocol import SEEDS
    from mind.session import create
    from mind.symbols import lower_policy
    from tritlab.asm import assemble
    from tritlab.network import KINDS, Model
    from tritlab.train import Kernel, fold_offset
    from tritlab.vm import VM

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(np is None, "optional NumPy")
class CrossDomain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.val, cls.pool, cls.test = domains.har()
        cls.main = read(ROOT / "results/domain/records.json")
        cls.offset = read(ROOT / "results/offset/records.json")
        cls.diag = read(ROOT / "results/domain/diagnostic-records.json")

    def test_shapes_and_pairs(self):
        self.assertEqual(len(self.main), 240)
        self.assertEqual(len(self.diag), 240)
        self.assertEqual(len(self.offset), 120)
        self.assertEqual([x["seed"] for x in self.offset if x["kind"] == "t3"], list(SEEDS))
        for s in SEEDS:
            train = domains.binary_outcomes(self.pool[1], s, "har")
            self.assertEqual(int((train == 1).sum()), 600)
            self.assertEqual(int((domains.binary_outcomes(np.arange(4), s, "har") == 1).sum()), 2)

    def test_mean_reports(self):
        self.assertEqual(domains.aggregate(self.main), read(ROOT / "results/domain/summary.json"))
        self.assertEqual(
            diagnosis.aggregate(self.diag, self.main), read(ROOT / "results/domain/diagnostic.json")
        )
        self.assertEqual(
            offset.aggregate(self.offset, self.main), read(ROOT / "results/offset/summary.json")
        )

    def test_folded_bias(self):
        sensor = self.val[0][:32]
        for k in KINDS:
            m = Model.read(ROOT / f"models/domain/har/101-{k}.tln")
            shifted = fold_offset(m, 8)
            self.assertEqual(shifted, Model.loads(shifted.dumps()))
            first = Kernel(m)(sensor - 8, True)
            second = Kernel(shifted)(sensor, True)
            for a, b in zip(first, second, strict=True):
                if k in ("t3", "t3a3"):
                    np.testing.assert_array_equal(a, b)
                else:
                    np.testing.assert_allclose(a, b, rtol=0, atol=1.0e-5)
            self.assertRaises(ValueError, fold_offset, m, 17)
        saved = read(ROOT / "models/offset/training.json")
        self.assertEqual(len(saved), 120)
        for r in saved:
            self.assertEqual(r["exported_accuracy"], r["validation"]["acc"])

    def test_no_drop_in_degenerate_cases(self):
        for r in self.diag:
            if r["failed"]:
                self.assertEqual((r["after"], r["before"]), (0, 0))
                self.assertEqual(r["action"]["center"]["natural"]["coverage"], 0)
                self.assertEqual(r["action"]["center"]["natural"]["utility"], 0)
        self.assertGreater(sum(int(k["failed"]) for k in self.diag), 0)

    def test_all_offset_artifacts(self):
        for seed, k in itertools.product(SEEDS, KINDS):
            path = ROOT / f"models/offset/{seed}-{k}.tln"
            m = Model.read(path)
            self.assertEqual(m.kind, k)
            self.assertEqual(m.dims, (561, 64, 32, 4))
            self.assertEqual(m.dumps(), path.read_bytes())

    def test_native_sensor_deployment(self):
        px = self.test[0][59].tolist()
        for dataset, folder in [("har", "domain/har"), ("har-offset", "offset")]:
            for k in ("t3", "t3a3"):
                m = Model.read(ROOT / f"models/{folder}/101-{k}.tln")
                lesson = create(m, 101, 128, dataset=dataset)
                ids, _, ok = lesson.book.encode(m, [px])
                value = int(lesson.feedback.states()[ids[0]]) if ok[0] else 0
                source = lower_policy(lesson.book, lesson.feedback, m, px)
                for b in (True, False):
                    out = VM(assemble(source, binary=b)).run().out
                    self.assertEqual(out, [int(ids[0]) + 1, int(ok[0]), value])
        self.assertRaises(ValueError, create, m, 101, 128, dataset="digits")
