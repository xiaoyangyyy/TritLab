"""Deterministic functional checks. No network needed, raw datasets not required."""

import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from calibrate import update_buffer
from datasets import graph_split, lm_windows
from fastheads import collection, grouped
from metrics import CAPS, gpt_bytes
from nets import DEFAULTS, SUPPORTED, Linear, create, quantize
from packed import decode, encode, fields, pack_ternary, targets, unpack_ternary
from reasoning import KINDS
from vision_text import cosine, plans

torch.set_num_threads(1)
BRIDGE = Path(__file__).resolve().parent / "bridge"


class Weights(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_groups(self):
        a = np.arange(243, dtype="u1")
        x = unpack_ternary(a, len(a) * 5)
        self.assertEqual(pack_ternary(x), a.tobytes())
        for n in range(1, 47):
            x = np.random.default_rng(n).integers(-1, 2, n)
            np.testing.assert_array_equal(unpack_ternary(pack_ternary(x), n), x)

    def test_bad_code(self):
        for b, n in [(bytes([243]), 5), (bytes([4]), 1), (b"", 4)]:
            with self.assertRaises(ValueError):
                unpack_ternary(b, n)
        with self.assertRaises(ValueError):
            pack_ternary([0, 2])

    def test_scale(self):
        w = torch.tensor([[0.0, 0.0, 0.0], [-1.0, 0.05, 3.0], [1.0, 1.0, 1.0]])
        q, s = quantize(w, "T3")
        self.assertTrue(torch.equal(q, torch.tensor([[0, 0, 0], [-1, 0, 1], [1, 1, 1]])))
        self.assertEqual(s.flatten().tolist(), [0.0, 2.0, 1.0])
        for mode, limit in [("W4", 7), ("W8", 127), ("T3", 1), ("B1", 1)]:
            q, s = quantize(w, mode)
            self.assertLessEqual(float(q.abs().max()), limit)
            self.assertTrue(torch.isfinite(s).all())

    def test_ste(self):
        layer = Linear(5, 3, bias=False)
        layer.mode = "T3"
        x = torch.randn(10, 5)
        y = layer(x)
        q, s = quantize(layer.weight, "T3")
        self.assertTrue(torch.equal(y, F.linear(x, q * s)))
        y.sum().backward()
        torch.testing.assert_close(layer.weight.grad, x.sum(0).expand(3, 5))

    def test_sizes(self):
        for k, d in CAPS.items():
            net = create("gpt", width=d)
            b, st = encode(net, "gpt", d, k)
            self.assertEqual(len(b), gpt_bytes(d, k))
            self.assertEqual(len(b), st["bytes"])
            self.assertLessEqual(len(b), 133000)
            self.assertGreater(gpt_bytes(d + 4, k), 133000)

    def test_recover_weights(self):
        for arch in DEFAULTS:
            m = create(arch, width=12 if arch == "gpt" else 7)
            for mode in (*SUPPORTED, "FP16"):
                buf, _ = encode(m, arch, 12 if arch == "gpt" else 7, mode)
                out, a, f, w = decode(buf)
                self.assertEqual((arch, mode), (a, f))
                for name, t in fields(out):
                    expected = m.state_dict()[name]
                    if mode == "FP16":
                        expected = expected.half().float()
                    elif mode != "FP32" and name in targets(m):
                        q, s = quantize(expected, mode)
                        expected = q * s
                    self.assertTrue(torch.equal(t, expected), name)

    def test_corruption(self):
        buf, _ = encode(create("cnn"), "cnn", 16, "T3")
        for s in [
            buf[:10],
            buf[:-1],
            bytes([buf[0] ^ 1]) + buf[1:],
            buf + b"0",
            buf[:111] + b"bad" + buf[114:],
        ]:
            with self.assertRaises(ValueError):
                decode(s)

    def test_running_stats(self):
        buf, _ = encode(create("cnn"), "cnn", 16, "T3")
        m = decode(buf)[0]
        for name, t in fields(m):
            if name.endswith("running_mean"):
                t.fill_(2.0)
        revised = update_buffer(buf, m)
        out = decode(revised)[0]
        self.assertNotEqual(revised, buf)
        for k, t in fields(out):
            self.assertTrue(torch.equal(t, m.state_dict()[k]))

    def test_predictions(self):
        for arch in DEFAULTS:
            if arch == "gpt":
                args = [torch.randint(65, (3, 14))]
            elif arch == "cnn":
                args = [torch.randn(3, 1, 28, 28)]
            else:
                args = [torch.rand(4, 1433).to_sparse(), torch.eye(4).to_sparse()]
            for kind in SUPPORTED:
                m = create(arch, kind).eval()
                packed, _ = encode(m, arch, DEFAULTS[arch], kind)
                frozen = decode(packed)[0]
                torch.testing.assert_close(m(*args), frozen(*args), rtol=0, atol=0)

    def test_init(self):
        for arch in DEFAULTS:
            bank = []
            for mode in SUPPORTED:
                torch.manual_seed(783)
                bank.append(torch.cat([p.detach().ravel() for p in create(arch, mode).parameters()]))
            for w in bank[1:]:
                self.assertTrue(torch.equal(w, bank[0]))


class Tasks(unittest.TestCase):
    def test_split(self):
        y = np.arange(2708) % 7
        ids = [graph_split(y, 101, b) for b in (2, 5, 10, 20)]
        pool, valid, test = ids[-1]
        for n, (u, v, t) in zip([2, 5, 10, 20], ids):
            self.assertEqual(len(set(u)), 7 * n)
            self.assertTrue(set(u) <= set(pool))
            np.testing.assert_array_equal(valid, v)
            np.testing.assert_array_equal(test, t)
            self.assertEqual(len(set(u) | set(t) | set(v)), len(u) + 1500)

    def test_graph_equivariance(self):
        torch.manual_seed(101)
        x = torch.rand(7, 1433)
        a = torch.rand(7, 7)
        perm = torch.randperm(7)
        net = create("gcn", "T3").eval()
        y = net(x.to_sparse(), a.to_sparse())
        z = net(x[perm].to_sparse(), a[perm][:, perm].to_sparse())
        torch.testing.assert_close(y[perm], z)

    def test_autoregressive(self):
        x = torch.randint(65, (1, 64))
        z = x.clone()
        z[:, 13:] = (z[:, 13:] + 1) % 65
        for mode in SUPPORTED:
            net = create("gpt", mode).eval()
            torch.testing.assert_close(net(x)[:, :13], net(z)[:, :13], rtol=0, atol=0)

    def test_windows(self):
        x, y = lm_windows(np.arange(131), 64)
        np.testing.assert_array_equal(x + 1, y)
        np.testing.assert_array_equal(y.ravel(), np.arange(1, 129))

    def test_sampling(self):
        tr = torch.arange(55000)
        order = plans("cnn", (tr, tr), 101, 2200, 250)
        for row in order.view(10, -1):
            self.assertTrue(torch.equal(row.sort().values, tr))
        u = plans("gpt", tr, 101, 2400, 32)
        self.assertTrue(u.min() >= 0 and u.max() + 64 < len(tr))
        self.assertTrue(torch.equal(u, plans("gpt", tr, 101, 2400, 32)))

    def test_schedule(self):
        self.assertAlmostEqual(cosine(1, 200, 5), 0.2)
        self.assertAlmostEqual(cosine(5, 200, 5), 1.0)
        self.assertAlmostEqual(cosine(200, 200, 5), 0.1)

    def test_grouped_forward_and_backward(self):
        for nch in [2, 33]:
            for kind in KINDS:
                nets, p = collection([101, 102], kind, nch)
                x = torch.randn(2, 10, 3, nch)
                y = torch.randint(0, 3, (2, 10))
                p = {k: v.requires_grad_() for k, v in p.items()}
                pred = grouped(p, x, kind)
                loss = F.cross_entropy(pred.flatten(0, 1), y.flatten()) * 2
                loss.backward()
                for j, net in enumerate(nets):
                    score = net(x[j])
                    torch.testing.assert_close(score, pred[j])
                    F.cross_entropy(score, y[j]).backward()
                    for key, prm in net.named_parameters():
                        torch.testing.assert_close(prm.grad, p[key].grad[j], atol=1e-6, rtol=1e-5)

    def test_unseen(self):
        for f in sorted(BRIDGE.glob("*.npz")):
            with np.load(f, allow_pickle=False) as p:
                seen = set(map(tuple, p["train_cases"]))
                unseen = set(map(tuple, p["cases"][p["held"]]))
                full = set(map(tuple, p["full_cases"]))
                self.assertEqual(len(full), 27)
                self.assertEqual(len(seen), 21)
                self.assertEqual(len(unseen), 6)
                self.assertFalse(seen & unseen)
                self.assertEqual(full, seen | unseen)
                self.assertEqual(len(p["full_y"]), 4200)
                self.assertEqual(len(p["train_y"]), 4200)
                self.assertTrue((p["full_id"] < 1200).all())
                self.assertTrue((p["train_id"] < 1200).all())

    def test_full_scene_grounding(self):
        self.assertEqual(len(list(BRIDGE.glob("*.npz"))), 20)
        for s in [101, 112, 120]:
            with np.load(BRIDGE / f"{s}.npz") as p:
                for k in ["fp32", "t3"]:
                    np.testing.assert_array_equal(p[k + "_rules"], p[k + "_bits"])
                for k in ["train", "full", "test"]:
                    rows = p["cases" if k == "test" else k + "_cases"]
                    np.testing.assert_array_equal(p[k + "_mask"], rows != 0)
                    np.testing.assert_array_equal(
                        np.maximum(np.minimum(rows[:, 0], rows[:, 1]), rows[:, 2]), p[k + "_y"]
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
