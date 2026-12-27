import csv
import json
import statistics
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Results(unittest.TestCase):
    def test_raw_predictions(self):
        data = json.loads((ROOT / "results/experiment.json").read_text())
        with (ROOT / "results/predictions.csv").open() as f:
            records = list(csv.DictReader(f))
        y = [int(row["label"]) for row in records]
        with (ROOT / "data/optdigits.tes").open() as f:
            self.assertEqual(y, [int(line.strip().split(",")[-1]) for line in f])
        for k, runs in data["runs"].items():
            self.assertEqual([run["seed"] for run in runs], data["seeds"])
            for run in runs:
                pred = [int(r[f"{k}_{run['seed']}"]) for r in records]
                cm = [[0] * 10 for _ in range(10)]
                for label, guess in zip(y, pred):
                    cm[label][guess] += 1
                self.assertEqual(cm, run["confusion"])
                correct = sum(cm[i][i] for i in range(10))
                self.assertEqual(correct, run["correct"])
                self.assertAlmostEqual(correct / len(y), run["acc"])
                f1 = statistics.mean(
                    2 * cm[i][i] / (sum(cm[i]) + sum(r[i] for r in cm)) for i in range(10)
                )
                self.assertAlmostEqual(f1, run["macro_f1"])
            stats = data["summary"][k]
            self.assertAlmostEqual(statistics.mean(x["acc"] for x in runs), stats["accuracy"])
            self.assertAlmostEqual(statistics.stdev(x["acc"] for x in runs), stats["sd"])
            self.assertEqual(stats["bytes"], (ROOT / "models" / f"{k}.tln").stat().st_size)

    def test_timing(self):
        def visit(v):
            if not isinstance(v, dict):
                return 0
            if "raw_us" in v:
                self.assertEqual(len(v["raw_us"]), 31)
                self.assertAlmostEqual(statistics.median(v["raw_us"]), v["median_us"])
                self.assertTrue(0 < v["p10_us"] <= v["median_us"] <= v["p90_us"])
                return 1
            return sum(visit(x) for x in v.values())

        t = json.loads((ROOT / "results/timing.json").read_text())
        self.assertGreaterEqual(visit(t), 24)
        self.assertTrue(all(v["differing_classes"] == 0 for v in t["native"]["validation"].values()))
