"""Small, offline checks of the schedule, pairing and signed interaction."""

import itertools
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import replication as rp
from spec import BATCH, STEPS, disk_bytes, samples


class Study(unittest.TestCase):
    def test_experiment_grid(self):
        jobs = list(rp.jobs())
        self.assertEqual(jobs, list(rp.jobs()))
        planned = set(
            (c, k, b, m, s)
            for (c, k), b, m, s in itertools.product(rp.CONDITIONS[1:], rp.LEVELS, rp.FORMATS, rp.SEEDS)
        )
        self.assertEqual(set(jobs), planned)
        self.assertEqual(len(jobs), 162)
        self.assertEqual(len({rp.filename(*j) for j in jobs}), 162)
        self.assertTrue(all(j[:2] == ("moby", 1) for j in jobs[:54]))
        self.assertEqual(sum(j[1] * STEPS * BATCH * rp.T for j in jobs), 928972800)
        for cap, m in itertools.product(rp.LEVELS, rp.FORMATS):
            d = rp.fit_width(cap, m)
            self.assertLessEqual(disk_bytes(d, m), cap)
            self.assertGreater(disk_bytes(d + 8, m), cap)

    def test_plan_is_immutable_after_first_run(self):
        with tempfile.TemporaryDirectory(dir=rp.ROOT) as tmp:
            root = Path(tmp)
            plan = root / "plan.md"
            plan.write_bytes(b"plan")
            with patch.object(rp, "BASE", root / "new"), patch.object(rp, "PLAN", plan):
                self.assertEqual(rp.freeze().read_text("ascii").strip(), rp.sha(b"plan"))
                r = rp.filename(*next(rp.jobs()))
                r.parent.mkdir(parents=True)
                r.write_text("{}", encoding="utf8")
                self.assertTrue(rp.freeze().is_file())
                plan.write_bytes(b"new plan")
                with self.assertRaises(ValueError):
                    rp.freeze()
                (rp.BASE / "protocol.sha256").unlink()
                with self.assertRaises(ValueError):
                    rp.freeze()

    def test_sample_prefix(self):
        for seed in rp.SEEDS:
            np.testing.assert_array_equal(
                samples(seed, 892315, STEPS, BATCH), samples(seed, 892315, STEPS * 3, BATCH)[:STEPS]
            )

    def test_exact_sign_probability(self):
        self.assertEqual(rp.sign_test([0] * 6), 1)
        self.assertEqual(rp.sign_test([1] * 6), 1 / 32)
        self.assertEqual(rp.sign_test([1, 1, 1, 1, 1, -1]), 7 / 32)
        self.assertEqual(rp.sign_test([-1] * 5 + [0]), 1 / 16)
        self.assertEqual(rp.sign_test([1, 1, 0, -1]), 1)

    def test_paired_contrast(self):
        # Include seed-level offsets and a different sign at each capacity.
        data = {}
        blocks = {}
        for (c, k), b, m in itertools.product(rp.CONDITIONS, rp.LEVELS, rp.FORMATS):
            key = c, k, b, m
            cost = (rp.LEVELS.index(b) - 1) * (1 if k == 1 else 0.25) if m == "T3" else 0
            base = 3 + 0.125 * np.arange(6)[:, None] + int(c == "tiny") + cost
            blocks[key] = np.broadcast_to(base, (6, 1742))
            data[key] = [
                dict(
                    d=8,
                    params=1,
                    bytes=b,
                    tokens=1,
                    test_bpc=x,
                    val_ppl=2**x,
                    test_acc=0.25,
                    clip_fraction=0.1,
                    best_step=200,
                )
                for x in base[:, 0]
            ]
        rows, contrasts, pairs = rp.summarize(data, blocks)
        self.assertEqual((len(rows), len(contrasts), len(pairs)), (36, 54, 324))
        main = [r for r in contrasts if r["primary"]]
        self.assertEqual(len(main), 1)
        c = main[0]
        self.assertEqual(
            (c["corpus"], c["schedule"], c["metric"], c["format"]), ("moby", 1, "C", "FP16")
        )
        self.assertEqual(
            (c["bpc"], c["low"], c["high"], c["positive"], c["p_sign"]), (2, 2, 2, 6, 1 / 32)
        )
        self.assertTrue(all(math.isclose(c[k], 2, abs_tol=2e-5) for k in ("block_low", "block_high")))
        self.assertEqual({r["bpc"] for r in contrasts if r["metric"] == "change_C"}, {-1.5})


if __name__ == "__main__":
    unittest.main(verbosity=2)
