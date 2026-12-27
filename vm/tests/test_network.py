import json
import struct
import unittest as u
import zlib
from pathlib import Path

from tritlab import rom
from tritlab.network import DEPLOY, KINDS, Layer, Model, compile_model
from tritlab.vm import VM

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[1]


class Portable(u.TestCase):
    def test_pack(self):
        for k in KINDS:
            m = Model.read(ROOT / "models" / f"{k}.tln")
            raw = m.dumps()
            self.assertEqual(Model.loads(raw), m)
            self.assertEqual(m.dims, (64, 64, 32, 10))
            self.assertEqual(
                len(raw),
                {"fp32": 26306, "int8": 6914, "b1": 1258, "tw": 1744, "t3": 1532, "t3a3": 1532}[k],
            )

    def test_invalid_model(self):
        raw = Model.read(ROOT / "models/t3.tln").dumps()
        for i in (0, 5, 10, len(raw) - 1):
            data = bytearray(raw)
            data[i] ^= 1
            with self.assertRaises(ValueError):
                Model.loads(data)
        for b in (
            raw[:-8],
            raw[:-4] + b"garbage",
            b"fake" + raw[4:-4],
            raw[:14] + b"\xff" + raw[15:-4],
        ):
            with self.assertRaises(ValueError):
                Model.loads(b + struct.pack("<I", zlib.crc32(b)))
        for kind, w, b in (("t3", 2, 1), ("t3", 1, 0.1), ("b1", 0, 1), ("fp32", float("nan"), 0)):
            with self.assertRaises(ValueError):
                Model(kind, 1, (Layer(((w,),), (b,), 1),))

    def test_custom_small_net(self):
        # Exact XOR with two hidden units computing positive and negative differences.
        m = Model(
            "t3a3", 2, (Layer(((1, -1), (-1, 1)), (-8, -8), 1), Layer(((-1, -1), (1, 1)), (-1, 1), 1))
        )
        for row, expected in [([0, 0], 0), ([16, 0], 1), ([0, 16], 1), ([16, 16], 0)]:
            self.assertEqual(m.predict(row), expected)
            dep = compile_model(m, row)
            self.assertEqual(VM(dep.program(), exact=True).run().out, [expected])
        for inp in [[0], [20, 1], [0, -1], [True, 0]]:
            with self.assertRaises(ValueError):
                m.predict(inp)

    def test_vm_models(self):
        with (ROOT / "data/optdigits.tes").open() as f:
            pixels = list(map(int, f.readline().split(",")))[:64]
        for k in DEPLOY:
            m = Model.read(ROOT / "models" / f"{k}.tln")
            dep = compile_model(m)
            self.assertEqual((ROOT / "models" / f"{k}.trm").read_bytes(), rom.dumps(dep.program()))
            expected = m.integer_trace(pixels)
            if k == "t3a3":
                self.assertTrue(all(abs(x) <= 1 for row in expected[:-1] for x in row))
            for exact, binary in ((False, False), (True, False), (False, True)):
                v = VM(dep.program(binary), exact=exact).reset(dict(enumerate(pixels))).run()
                self.assertEqual([v.mem[a : a + n] for a, n in dep.regions], expected)
                self.assertEqual(v.out, [m.predict(pixels)])
                self.assertFalse(v.sticky)


@u.skipIf(np is None, "NumPy not installed")
class Training(u.TestCase):
    def test_data_split(self):
        from tritlab.train import load_split, split_indices

        x, y = load_split("tra")
        a, b = split_indices(y)
        self.assertEqual((len(a), len(b)), (3439, 384))
        self.assertEqual(sorted([*a, *b]), list(range(len(x))))
        self.assertEqual(load_split("tes")[0].shape, (1797, 64))

    def test_gradients(self):
        from tritlab.train import forward, gradients, scores

        rng = np.random.default_rng(19)
        params = [
            (rng.uniform(-0.2, 0.2, (a, b)).astype("f"), np.zeros(b, dtype="f"))
            for a, b in [(3, 4), (4, 2)]
        ]
        x = rng.uniform(0, 1, (5, 3)).astype("f")
        y = np.array([0, 1, 0, 1, 1])
        z, c = forward("fp32", params, x, np.float32(1))
        grad = gradients(z, y, c)
        for ps, gs in zip(params, grad):
            for p, g in zip(ps, gs):
                for i in np.ndindex(p.shape):
                    vals = []
                    orig = p[i]
                    for d in (0.001, -0.001):
                        p[i] = orig + d
                        vals.append(scores(forward("fp32", params, x, np.float32(1))[0], y)["loss"])
                    p[i] = orig
                    self.assertAlmostEqual(float(g[i]), (vals[0] - vals[1]) / 0.002, delta=0.0002)

    def test_seed_repeat_and_learning(self):
        from tritlab.train import train, train_valid

        data = train_valid()
        a = train("t3", seed=9, epochs=5, dataset=data)
        b = train("t3", seed=9, epochs=5, dataset=data)
        self.assertEqual(a.model.dumps(), b.model.dumps())
        self.assertLess(a.history[a.best_epoch]["loss"], a.history[0]["loss"])
        self.assertGreater(a.history[a.best_epoch]["acc"], 0.75)

    def test_saved_metrics(self):
        from tritlab.train import Kernel, load_split

        x, y = load_split("tes")
        report = json.loads((ROOT / "results/experiment.json").read_text(encoding="utf8"))
        for k in KINDS:
            m = Model.read(ROOT / "models" / f"{k}.tln")
            logits = Kernel(m)(x)
            self.assertTrue(np.isfinite(logits).all())
            row = report["runs"][k][0]
            self.assertEqual(int((logits.argmax(axis=1) == y).sum()), row["correct"])
            self.assertGreater(row["acc"], 0.90)

    def test_rounding_consistency(self):
        from tritlab.train import Kernel, round_away

        x = np.array([-0.5, 0.5, -1.5, 1.5, 0], dtype="f")
        self.assertEqual(round_away(x).tolist(), [-1, 1, -2, 2, 0])
        for k in DEPLOY:
            m = Model.read(ROOT / "models" / f"{k}.tln")
            px = np.random.default_rng(12).integers(0, 17, (100, 64), dtype=np.int32)
            t = Kernel(m)(px, True)
            for i, row in enumerate(px.tolist()):
                self.assertEqual(m.integer_trace(row), [a[i].tolist() for a in t])
