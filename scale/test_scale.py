"""CPU-only unit tests and optional checks against independently captured CUDA results."""

import itertools
import math
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analyze import ci, slope
from arithmetic import VARIANTS, tasks
from bounded import first_qualified, qualify
from codec import (
    blob_from_training,
    checkpoint_buffer,
    dense,
    fields,
    pack,
    parse,
    slot_bytes,
    slot_digest,
    unpack,
)
from cpu import Decoder, cdf
from efficiency import compare, mark
from inference import signed_nibbles
from process_memory import untrained
from resample import weights
from sensitivity import jobs
from spec import (
    BATCH,
    CAPS,
    MODES,
    QUANT,
    ROOT,
    SEEDS,
    STEPS,
    WIDTHS,
    T,
    V,
    configurations,
    corpus,
    disk_bytes,
    fit_width,
    initial,
    layout,
    matrix,
    params,
    parts,
    samples,
    schedule,
    sha,
    targets,
)
from sweep import queue
from train import choose_keep


class TargetSelection(unittest.TestCase):
    def test_first_qualified(self):
        rows = [{"train": {"best_val": math.log(x)}} for x in (9, 7, 8, 5)]
        self.assertEqual(first_qualified(rows, 7), (rows[1], 2))
        self.assertEqual(first_qualified(rows, 4.99), (None, 4))
        self.assertEqual(first_qualified(rows, 8.5), (rows[1], 2))
        self.assertEqual(first_qualified(rows, 6), (rows[3], 4))
        with self.assertRaises(ValueError):
            qualify({}, (96, 64))

    def test_no_qualified(self):
        data = {(64, m, 101): {"tokens": 1024, "train": {"best_val": math.log(8)}} for m in MODES}
        summary, detail = qualify(data, (64,), (101,), (7,))
        self.assertEqual(len(detail), len(MODES))
        for item in summary:
            self.assertEqual(item["hits"], 0)
            self.assertIsNone(item["ppl"])
            self.assertEqual(item["mean_search_tokens"], 1024)


class Codec(unittest.TestCase):
    def test_mapped_export_and_reuse(self):
        d = 96
        with tempfile.TemporaryDirectory(dir=ROOT) as sub:
            mapped = checkpoint_buffer(disk_bytes(d, "FP32"), True, Path(sub))
            for seed in (101, 102):
                master = {
                    key: SimpleNamespace(get=lambda n, x=arr: x.reshape(n))
                    for key, arr, _ in initial(d, seed)
                }
                model = SimpleNamespace(mode="FP32", d=d, master=master)
                ram, _ = blob_from_training(model)
                sample, _ = blob_from_training(model, mapped)
                self.assertIs(sample, mapped)
                self.assertEqual(sha(sample), sha(ram))
                self.assertEqual(sha(sample), sha(untrained(d, "FP32", seed)))
                self.assertEqual(parse(sample), (d, "FP32", len(ram)))
            mapped.close()
            self.assertFalse(list(Path(sub).iterdir()))

    def test_all_ternary_bytes(self):
        codes = np.array(list(itertools.product([-1, 0, 1], repeat=5)), np.int8)
        raw = pack(codes, "T3")
        self.assertEqual(set(raw), set(range(243)))
        np.testing.assert_array_equal(unpack(raw, codes.size, "T3"), codes.ravel())
        for illegal in range(243, 256):
            with self.assertRaises(ValueError):
                unpack(bytes([illegal]), 5, "T3")

    def test_partial_groups(self):
        rng = np.random.default_rng(2)
        for n in range(1, 53):
            q = rng.integers(-1, 2, n, dtype="i1")
            np.testing.assert_array_equal(unpack(pack(q, "T3"), n, "T3"), q)
        for n in range(1, 5):
            with self.assertRaises(ValueError):
                unpack(bytes([3**n]), n, "T3")
        for x in (-2, 2):
            with self.assertRaises(ValueError):
                pack([x], "T3")

    def test_integer_encodings(self):
        for mode, r in [("INT4", 7), ("INT8", 127)]:
            q = np.repeat(np.arange(-r, r + 1, dtype="i1"), 2)
            np.testing.assert_array_equal(unpack(pack(q, mode), len(q), mode), q)
        for x in (15, 240, 255):
            with self.assertRaises(ValueError):
                unpack(bytes([x]), 2, "INT4")
        with self.assertRaises(ValueError):
            unpack(bytes([128]), 1, "INT8")

    def test_layout_integrity(self):
        for d in {d for d, m in configurations()}:
            fields_ = layout(d)
            self.assertEqual(sum(math.prod(a) for a in fields_.values()), params(d))
            self.assertEqual(sum(math.prod(a) for k, a in fields_.items() if matrix(k)), 36 * d * d)
            self.assertEqual(sum(a[0] for k, a in fields_.items() if matrix(k)), 27 * d)
            self.assertEqual(sum(1 for k in fields_ if matrix(k)), 12)
            for m in MODES:
                per = {"INT8": 1, "INT4": 2, "T3": 5}.get(m)
                total = 24
                for key, shape, _loc in parts(d):
                    n = math.prod(shape)
                    total += (
                        4 * shape[0] + math.ceil(n / per)
                        if matrix(key) and per
                        else n * (2 if m == "FP16" else 4)
                    )
                self.assertEqual(total, disk_bytes(d, m))
        for d in [-8, 0, 7, 12, 2049, 4104]:
            with self.assertRaises(ValueError):
                layout(d)

    def test_capacity(self):
        widths = set()
        for cap in CAPS:
            for mode in MODES:
                d = fit_width(cap, mode)
                self.assertLessEqual(disk_bytes(d, mode), cap)
                self.assertGreater(disk_bytes(d + 8, mode), cap)
                self.assertEqual(d % 8, 0)
                widths.add((d, mode))
        self.assertEqual(len(widths), 5 * len(CAPS))
        self.assertEqual(params(1024), 37895168)
        self.assertEqual(params(2048), 151287808)
        self.assertEqual(params(2112), 160881600)
        self.assertEqual(disk_bytes(96, "T3"), 131664)

    def test_stream_and_padding(self):
        for m in MODES:
            d = fit_width(CAPS[0], m)
            raw = untrained(d, m)
            slot = slot_bytes(raw, CAPS[0])
            self.assertEqual(len(slot), CAPS[0])
            self.assertEqual(sha(slot), slot_digest(raw, CAPS[0]))
            self.assertEqual(parse(slot, True), (d, m, disk_bytes(d, m)))
            self.assertEqual(sum(v.size for k, v in dense(slot, True)), params(d))
            with self.assertRaises(ValueError):
                parse(slot)
            with self.assertRaises(ValueError):
                parse(slot[:-1] + b"\1", True)
            for change in [raw[:-1], raw + b"\0", b"bad", b"\0" * 24]:
                with self.assertRaises(ValueError):
                    parse(change)
            for offset in (0, 1, 9, 13, 20, 29, -1):
                x = bytearray(raw)
                x[offset] ^= 1
                with self.assertRaises(ValueError):
                    parse(x)

    def test_scale_and_finite_checks(self):
        d = 40
        for m in MODES:
            buf = untrained(d, m)
            if m in QUANT:
                off = 24 + 4 * (T + V + 2) * d
                struct.pack_into("<f", buf, off, -1.0)
            else:
                struct.pack_into("<e" if m == "FP16" else "<f", buf, 24, float("inf"))
            struct.pack_into("<I", buf, 20, zlib.crc32(buf[24:], zlib.crc32(buf[:20])))
            with self.assertRaises(ValueError):
                list(fields(buf))


class Analysis(unittest.TestCase):
    def test_clock_floor_and_selection(self):
        row = dict(
            id="tiny",
            d=64,
            mode="T3",
            seed=101,
            train=dict(
                setup_10_s=0.5,
                trace=[
                    dict(step=200, wall_ms=250, val=2.0),
                    dict(step=400, wall_ms=250, val=3.0),
                    dict(step=600, wall_ms=300, val=1.0),
                ],
            ),
        )
        self.assertIsNone(mark(row, 0.74)["chosen_val_bpc"])
        self.assertEqual(mark(row, 0.75)["chosen_step"], 200)
        self.assertEqual(mark(row, 1)["last_step"], 400)
        self.assertEqual(mark(row, 1)["chosen_step"], 200)
        self.assertEqual(mark(row, 1.3)["chosen_step"], 600)
        entries = {(64, m, s): dict(row, seed=s, mode=m) for m in MODES for s in (101, 102)}
        entries[64, "T3", 102]["train"] = dict(row["train"], setup_10_s=4)
        data, raw = compare(entries, (101, 102), (64,), ())
        self.assertEqual((len(data), len(raw)), (5, 10))
        self.assertIsNone(data[-1]["val_ppl"])
        self.assertEqual(data[-1]["reached"], 1)
        self.assertTrue(all(r["time_diff"] is None for r in data))
        self.assertAlmostEqual(data[0]["trajectory_ppl"], math.exp(2.0))

    def test_circular_weights(self):
        for n, k in [(9, 1), (9, 4), (9, 9), (1742, 16), (1742, 64)]:
            pos, seeds = weights(n, k, 6, 20)
            self.assertTrue(np.all(pos >= 0) and np.all(seeds >= 0))
            np.testing.assert_allclose(pos.sum(1), 1, atol=2e-6)
            np.testing.assert_allclose(seeds.sum(1), 1, atol=2e-6)
            if n == k:
                np.testing.assert_allclose(pos, 1 / n)
            rng = np.random.default_rng(67103)
            sampled = rng.multinomial(6, [1 / 6] * 6, size=20)
            windows = rng.integers(0, n, (20, math.ceil(n / k)), dtype=np.int32)
            manual = np.stack(
                [np.bincount((r[:, None] + np.arange(k)).ravel()[:n] % n, minlength=n) for r in windows]
            )
            np.testing.assert_allclose(pos, manual / n, atol=1e-7)
            np.testing.assert_allclose(seeds, sampled / 6, atol=1e-7)

    def test_int4_repack(self):
        vals = np.array(list(itertools.product(range(-7, 8), repeat=2)), dtype=np.int8)
        b = np.frombuffer(pack(vals, "INT4"), np.uint8)
        result = signed_nibbles(b)
        actual = np.column_stack((result & 15, result >> 4)).astype(np.int8)
        actual[actual >= 8] -= 16
        np.testing.assert_array_equal(actual, vals)

    def test_rate_design(self):
        extras = list(jobs(SEEDS))
        self.assertEqual(len(extras), 360)
        self.assertEqual(len(list(jobs(SEEDS, "regular"))), 300)
        self.assertEqual(len(list(jobs(SEEDS, "large"))), 60)
        self.assertEqual(len(set(extras)), len(extras))
        self.assertEqual({q[-1] for q in extras}, {0.25, 0.5})
        self.assertTrue(all((d, m) in configurations() for d, m, s, r in extras))


class Design(unittest.TestCase):
    def test_grid(self):
        q = list(queue(SEEDS, "all"))
        self.assertEqual(len(q), len(set(q)))
        self.assertEqual(set(q), {(d, m, s) for d, m in configurations() for s in SEEDS})
        self.assertEqual(len(list(queue(SEEDS, "primary"))), 444)
        self.assertEqual(len(list(queue(SEEDS, "extension"))), 120)

    def test_supplements(self):
        tests = list(tasks())
        self.assertEqual(len(tests), 29)
        self.assertEqual(len({(d, m) for _, d, m in tests}), 29)
        self.assertEqual(sum(len(VARIANTS[m]) for _, d, m in tests), 63)
        cases = configurations()
        self.assertTrue(all((d, m) in cases for _, d, m in tests))
        kept = [(d, m) for d, m in cases if choose_keep(d, m, 101)]
        self.assertEqual(len(kept), 21)
        self.assertTrue(all((fit_width(CAPS[-1], m), m) in kept for m in MODES))
        self.assertTrue(all(not choose_keep(d, m, 102) for d, m in cases))

    def test_data(self):
        t, v, h, s = corpus()
        self.assertEqual((len(t), len(v), len(h), len(s)), (892315, 111539, 111540, 65))
        self.assertEqual(targets(v), 111488)
        self.assertEqual(targets(h), 111488)
        for seed in SEEDS:
            ix = samples(seed, len(t), STEPS, BATCH)
            self.assertGreaterEqual(ix.min(), 0)
            self.assertLess(ix.max() + T, len(t))
            self.assertEqual(sha(ix), sha(samples(seed, len(t), STEPS, BATCH)))

    def test_training(self):
        for d in WIDTHS:
            cfg = schedule(d, STEPS)
            self.assertTrue(np.isfinite(cfg).all())
            self.assertAlmostEqual(float(cfg[-1, 0] / cfg[99, 0]), 0.1, places=6)
            self.assertTrue((np.diff(cfg[:100, 0]) > 0).all())
            self.assertTrue((np.diff(cfg[99:, 0]) <= 0).all())

    def test_stats(self):
        self.assertEqual(ci([1.0]), (1.0, None, None))
        a, b, c = ci([1, 2, 3, 4, 5, 6])
        self.assertEqual(a, 3.5)
        self.assertAlmostEqual(c - a, 2.570581836 * math.sqrt(3.5 / 6))
        self.assertAlmostEqual(b + c, 7)
        self.assertAlmostEqual(slope([1, 2, 4, 8], [1, -1, -5, -13]), -2)


class Network(unittest.TestCase):
    def test_streaming_decoder(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as sub:
            for m in MODES:
                d = fit_width(CAPS[0], m)
                b = slot_bytes(untrained(d, m), CAPS[0])
                file = Path(sub) / (m + ".slot")
                file.write_bytes(b)
                x = np.arange(128).reshape(2, 64) % 65
                net = Decoder(file, stream=True)
                self.assertEqual(len(net.deferred), 12)
                self.assertEqual(len(net.layers), 1)
                np.testing.assert_allclose(net.forward(x), Decoder(b).forward(x), atol=1e-5, rtol=0)
                del net

    def test_causality(self):
        x = np.arange(64)[None, :]
        y = x.copy()
        y[:, 19:] = 3
        for m in MODES:
            net = Decoder(untrained(40, m, 123))
            a, b = net.forward(np.vstack((x, y)))
            np.testing.assert_allclose(a[:19], b[:19], atol=1e-6)
            self.assertGreater(float(np.max(np.abs(a[19:] - b[19:]))), 0.1)
            self.assertEqual(net.sample("a", 7, 99), net.sample("a", 7, 99))
            with self.assertRaises(ValueError):
                net.sample("中", 2)

    def test_cdf(self):
        x = np.linspace(-7, 7, 1001, dtype=np.float32)
        f = np.array([0.5 + 0.5 * math.erf(u / math.sqrt(2)) for u in x])
        self.assertLess(np.max(np.abs(cdf(x) - f)), 3e-7)

    def test_number_of_trits_and_int_codes(self):
        for m in QUANT:
            raw = untrained(96, m, 83)
            for _name, shape, c, s in fields(raw):
                if s is None:
                    continue
                q = unpack(c, math.prod(shape), m)
                self.assertLessEqual(np.max(np.abs(q)), {"INT4": 7, "INT8": 127, "T3": 1}[m])
                if m == "T3":
                    self.assertEqual(set(q.tolist()), {-1, 0, 1})

    @unittest.skipUnless((ROOT / "checks/forward/96-FP32.npz").exists(), "optional local GPU captures")
    def test_independent_forward(self):
        for m in MODES:
            path = ROOT / "checks" / "forward" / ("96-" + m)
            data = np.load(path.with_suffix(".npz"))
            dec = Decoder(path.with_suffix(".tdl"))
            z = dec.forward(data["eval_x"])
            np.testing.assert_allclose(z, data["eval_z"], atol=0.002 if m != "FP32" else 0.00001, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
