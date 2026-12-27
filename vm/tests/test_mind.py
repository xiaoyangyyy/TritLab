"""Unsupervised induction, feedback accounting, inference lowering and statistics."""

import itertools
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from mind import domains as cross
    from mind import online as o
    from mind import protocol as p
    from mind import reason as r
    from mind import symbols as s
    from mind.audit import demo, read, score_check
    from mind.induction import candidates, induce
    from mind.session import Session, create
    from mind.study import estimates, summarize
    from tritlab.asm import assemble
    from tritlab.network import Model
    from tritlab.train import load_split
    from tritlab.vm import VM

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/mind"


@unittest.skipIf(np is None, "optional NumPy")
class Perception(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m, cls.book, cls.f = demo()
        cls.x, cls.y, cls.ids = p.transfer_data()
        cls.tx, cls.ty = load_split("tes")
        cls.h = s.hidden(cls.m, cls.x)

    def test_disjoint(self):
        indexes, _, labels = p.splits()
        flat = np.concatenate(list(indexes.values()))
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual([len(v) for v in indexes.values()], [1680, 308, 480, 720])
        self.assertEqual([int((labels[v] >= 8).sum()) for v in indexes.values()], [0, 0, 0, 240])
        self.assertEqual(np.bincount(self.y).tolist(), [120] * 10)
        for k in ("base", "valid"):
            self.assertFalse(np.isin(self.ids, indexes[k]).any())

    def test_unlabelled_rebuild(self):
        old = s.discover(self.h[:480], s.model_id(self.m))
        self.assertEqual(old, s.Dictionary.from_dict(read(RESULT / "initial-t3.json")))
        expanded = s.expand(old, self.h[:480], self.h[480:])
        self.assertEqual(self.book, expanded)
        self.assertEqual((len(old.vectors), len(expanded.vectors)), (19, 34))
        self.assertEqual(expanded.vectors[:19], old.vectors)
        self.assertEqual(sum(expanded.counts), 1200)
        ids = expanded.recognize(self.h)[0]
        for i, rows in enumerate(expanded.examples):
            for j in rows:
                self.assertEqual(ids[j], i)

    def test_zero_input_and_threshold_equality(self):
        d = s.Dictionary("a" * 64, ((1024, 0), (0, 1024)), (1024, 1024), (5, 5), ((), ()), 2)
        idx, _, ok = d.recognize(np.array([[0, 0], [2, 0], [-1, -1], [1, 1], [0, 8]], np.int32))
        self.assertEqual(idx.tolist(), [0, 0, 0, 0, 1])
        self.assertEqual(ok.tolist(), [False, True, False, False, True])

    def test_integer_dot_tie_break(self):
        h = np.array([[7, 3, 12, -2, 9], [-5, 4, 8, -6, 2]], dtype=np.int32)
        # Opposite signs in the small dot products make per-coordinate normalization fragile.
        w = np.array([[121, 67, 155, 664, 42], [124, 60, 155, 664, 42]], dtype=np.int32)
        self.assertEqual((h @ w.T)[0, 0], (h @ w.T)[0, 1])
        self.assertEqual(s.assign(h, w)[0].tolist(), (h @ w.T).argmax(1).tolist())
        for seed in p.SEEDS:
            model = Model.read(ROOT / f"models/mind/{seed}-t3.tln")
            hidden = s.hidden(model, np.vstack((self.x, self.tx)))
            old = s.discover(hidden[:480], s.model_id(model))
            book = s.expand(old, hidden[:480], hidden[480:1200])
            for d in (old, book):
                gold = (hidden @ np.asarray(d.vectors).T).argmax(1)
                self.assertTrue(np.array_equal(d.recognize(hidden)[0], gold))

    def test_bad_dictionaries_and_encoder_binding(self):
        doc = self.book.to_dict()
        for patch in [
            dict(format="bad"),
            dict(counts=[]),
            dict(vectors=[None]),
            dict(encoder="?" * 64),
            dict(first=0),
            dict(cuts=["x"] * 34),
            dict(first=True),
        ]:
            self.assertRaises(ValueError, s.Dictionary.from_dict, {**doc, **patch})
        self.assertRaises(ValueError, s.discover, np.zeros((16, 32)), self.book.encoder)
        self.assertRaises(ValueError, s.discover, np.full((2, 3), np.nan), self.book.encoder)
        self.assertRaises(ValueError, s.expand, self.book, self.h[:-1], self.h)
        m = demo(kind="fp32")[0]
        self.assertRaises(ValueError, self.book.encode, m, self.tx[:1])
        self.assertRaises(ValueError, s.lower_policy, self.book, self.f, m)

    def test_new_clusters_from_unknowns(self):
        a = np.tile([1, 0], (10, 1))
        b = np.tile([0, 1], (10, 1))
        old = s.discover(a, "1" * 64)
        larger = s.expand(old, a, b)
        self.assertEqual(len(larger.vectors), 2)
        self.assertEqual(larger.recognize(b)[0].tolist(), [1] * 10)
        self.assertEqual(s.expand(old, a, a).vectors, old.vectors)
        self.assertEqual(s.expand(old, a, b, cap=1).vectors, old.vectors)

    def test_all_model_files(self):
        for domain in cross.DOMAINS:
            for seed, k in itertools.product(p.SEEDS, cross.KINDS):
                f = cross.path_for(k, seed, domain, ROOT / "models/domain", ROOT / "models/mind")
                raw = f.read_bytes()
                m = Model.loads(raw)
                self.assertEqual(m.kind, k)
                self.assertEqual(m.dumps(), raw)
                self.assertEqual(m.dims, (64, 64, 32, 8) if domain == "digits" else (561, 64, 32, 4))

    def test_tasm_and_reference_each_gate(self):
        for j, gate in itertools.product([0, 8, 9, 218], [-1, 0, 1]):
            pixels = self.tx[j].tolist()
            d = s.grounded(self.book, self.f, self.m, pixels, gate)
            src = s.lower_policy(self.book, self.f, self.m, pixels, gate)
            expected = [int(d["nearest"][1:]), int(d["accepted"]), d["knowledge"].infer()["value"]]
            for binary in (True, False):
                vm = VM(assemble(src, binary=binary)).run()
                self.assertEqual(vm.out, expected)
                self.assertFalse(vm.sticky)
        self.assertEqual(VM(assemble(src), exact=True).run().out, expected)

    def test_t3a3_native(self):
        m = Model.read(ROOT / "models/domain/digits/101-t3a3.tln")
        sess = create(m, 101, 128)
        self.assertTrue(np.isin(s.hidden(m, self.x), [-1, 0, 1]).all())
        px = self.tx[8].tolist()
        d = s.grounded(sess.book, sess.feedback, m, px)
        vm = VM(assemble(s.lower_policy(sess.book, sess.feedback, m, px)), exact=True).run()
        self.assertEqual(
            vm.out, [int(d["nearest"][1:]), int(d["accepted"]), d["knowledge"].infer()["value"]]
        )

    def test_session_replays(self):
        sess = create(self.m, 101, 128)
        self.assertEqual(sess.feedback.to_dict(), self.f.to_dict())
        active = create(self.m, 101, 128, True)
        self.assertNotEqual(active.events, sess.events)
        self.assertEqual(active.book, sess.book)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "test.json"
            active.save(path)
            self.assertEqual(Session.load(path), active)
            doc = read(path)
            doc["book"]["vectors"][0][0] += 1
            path.write_text(json.dumps(doc))
            self.assertRaises(ValueError, Session.load, path)

    def test_external_feedback_event_revision_and_retraction(self):
        sess = Session(self.book, {})
        for _ in range(4):
            sess = sess.amend("a", 0, 1)
        self.assertEqual(sess.summary()["events"], 1)
        self.assertEqual(int(sess.feedback.states()[0]), 0)
        taught = sess.amend("b", 0, 1)
        self.assertEqual(taught.summary()["rules"], {"S001": 1})
        self.assertEqual(taught.amend("b", 0, -1).summary()["rules"], {})
        self.assertEqual(taught.retract("b"), sess)
        self.assertRaises(ValueError, sess.retract, "unknown")
        self.assertRaises(ValueError, sess.amend, "c", 34, 1)
        self.assertRaises(ValueError, sess.amend, "c", 1, 0)

    def test_sensor_protocol(self):
        base, val, transfer, test = cross.har()
        self.assertEqual([len(x) for x, y in (base, val, transfer, test)], [2000, 749, 1200, 2947])
        self.assertFalse((base[1] >= 4).any())
        self.assertFalse((val[1] >= 4).any())
        self.assertEqual(int((test[1] >= 4).sum()), 952)
        with np.load(ROOT / "data/har.npz") as x:
            groups = list(map(set, np.split(x["subject"], [2000, 2749, 3949])))
            for a, b in itertools.combinations(groups, 2):
                self.assertFalse(a & b)


@unittest.skipIf(np is None, "optional NumPy")
class Learning(unittest.TestCase):
    def test_feedback_validation(self):
        f = s.Feedback(3)
        for ids, labels in [
            ([-1], [1]),
            ([4], [-1]),
            ([1], [0]),
            ([False], [1]),
            ([1, 2], [1]),
            ([1], [1.0]),
        ]:
            self.assertRaises(ValueError, f.update, ids, labels)
        for bad in [
            None,
            {},
            dict(good=None, bad=None),
            dict(good=[-1], bad=[1]),
            dict(good=[True], bad=[1]),
        ]:
            self.assertRaises(ValueError, s.Feedback.from_dict, bad)
        self.assertEqual(f.to_dict(), dict(good=[0] * 3, bad=[0] * 3))

    def test_decision_boundaries(self):
        counts = list(itertools.product(range(18), repeat=2))
        for start in range(0, len(counts), 90):
            rows = counts[start : start + 90]
            f = s.Feedback.from_dict(dict(good=[a for a, b in rows], bad=[b for a, b in rows]))
            self.assertTrue(np.array_equal(o.open_decisions(f.margin), f.states()))
        f = s.Feedback(2).update([0, 0, 1, 1], [1, 1, -1, -1])
        kb = f.rules()
        self.assertEqual(kb.infer({"S001": 1, "enabled": 1})["value"], 1)
        self.assertEqual(kb.infer({"S002": 1, "enabled": 1})["value"], -1)
        self.assertEqual(kb.infer({"S001": 1, "S002": 1, "enabled": 1})["conflicts"], ["route"])
        self.assertEqual(s.Feedback(2).rules().infer({"enabled": 1})["value"], 0)

    def test_compositions_disjoint(self):
        y = np.tile(np.arange(10), 100)
        train = r.scenarios(y, 101, training=True)
        test = r.scenarios(y, 101, training=False)
        self.assertEqual(len(train[2]), 4200)
        self.assertEqual(int(test[3].sum()), 1200)
        self.assertFalse(train[3].any())
        self.assertEqual(set(map(tuple, test[-1][test[3]])), set(p.HOLDOUT))
        self.assertEqual(set(map(tuple, train[-1])) & set(p.HOLDOUT), set())
        self.assertTrue(np.array_equal(r.tri_formula(test[-1]), test[2]))
        self.assertTrue(np.array_equal(r.two_rail(test[-1]), test[2]))

    def test_formal_induction(self):
        raw = np.array(r.TRUTH, dtype=np.int8)
        self.assertEqual(len(list(candidates())), 96)
        # If a different ground truth is provided, learn the different function.
        for candidate in candidates():
            y = candidate.predict(raw)
            fit, record = induce(raw, y)
            self.assertEqual(record["mistakes"], 0)
            self.assertTrue(np.array_equal(fit.predict(raw), y))
        self.assertRaises(ValueError, induce, raw, raw[:, 0] * 2)
        self.assertRaises(ValueError, induce, raw[:0], raw[:0, 0])

    def test_query_queues_and_metrics(self):
        idx = np.array([0, 0, 2, 1, 1, 1, 2, 2, 3])
        order = o.uniform_order(len(idx), 101)
        picks = o.active_symbols(idx, order)
        self.assertEqual(sorted(picks), list(range(9)))
        self.assertEqual(len(set(idx[picks[:4]])), 4)
        target = np.array([1, -1, 1, -1, 1])
        scores = np.array([0, 1, -0.2, -1, 1 / 3])
        novel = np.array([0, 0, 0, 1, 1], bool)
        tie = np.array([2, 4, 1, 0, 3])
        result = o.metrics(target, scores, novel, tie)
        self.assertEqual(result["fixed"]["defer"], 1)
        self.assertEqual(result["natural"]["defer"], 3)
        self.assertEqual(result["natural"]["utility"], -0.2)
        score_check(scores, target, tie, novel, result)
        result["fixed"]["wrong"] += 1
        self.assertRaises(AssertionError, score_check, scores, target, tie, novel, result)

    def test_order_stats(self):
        pos = np.array([False, False, True, True])
        self.assertEqual(o.auc(pos, np.arange(4)), 1.0)
        self.assertEqual(o.auc(pos, np.ones(4)), 0.5)
        self.assertEqual(o.ari(pos.astype(int), 1 - pos.astype(int)), 1.0)
        self.assertEqual(estimates([0.0] * 20)["high"], 0)
        self.assertRaises(ValueError, summarize, [])
        self.assertRaises(ValueError, summarize, [dict(kind="a", seed=1)] * 2)

    def test_raw_score_replay_all_models(self):
        runs = read(RESULT / "study.json")["runs"]
        self.assertEqual(len(runs), 80)
        _, ty = load_split("tes")
        for t in runs:
            with np.load(RESULT / "rows" / f"{t['seed']}-{t['kind']}.npz") as raw:
                y = o.outcome(ty, t["seed"])
                self.assertTrue(np.array_equal(raw["target"], y))
                self.assertTrue(np.array_equal(raw["logic_rules"], raw["logic_bits"]))
                for k in ("symbols", "head", "guarded", "knn", "query_symbols"):
                    score_check(raw[k + "_128"], y, raw["tie"], ty >= 8, t["learning"]["128"][k])
        self.assertEqual(summarize(runs), read(RESULT / "summary.json"))
