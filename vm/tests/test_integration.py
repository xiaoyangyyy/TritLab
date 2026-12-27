import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tritlab.asm import assemble
from tritlab.learning import fit
from tritlab.memory import PackedRAM
from tritlab.numeric import Format, sign
from tritlab.validation import crosscheck
from tritlab.vm import VM

ROOT = Path(__file__).resolve().parents[1]


class Integration(unittest.TestCase):
    def test_cpu_learning(self):
        src = (ROOT / "examples/learn_xor.tasm").read_text(encoding="utf8")
        for opts in (dict(exact=True), dict(exact=False)):
            vm = VM(assemble(src), **opts).run()
            self.assertEqual(vm.out, [283, -1, 1, 1, -1])
            w = vm.mem[:9]
            self.assertTrue(all(t in (-1, 0, 1) for t in w))
            self.assertFalse(vm.sticky)
            for x in (-1, 1):
                for y in (-1, 1):
                    h = [sign(w[j] * x + w[j + 1] * y + w[j + 2]) for j in (0, 3)]
                    self.assertEqual(sign(h[0] * w[6] + h[1] * w[7] + w[8]), 1 if x != y else -1)

    def test_learning_metrics(self):
        result = fit()
        self.assertEqual(result["search"], 27)
        self.assertEqual(result["learned"]["weights"], [1, -1, 1])
        self.assertGreater(result["learned"]["gain"], result["original"]["gain"])
        for item in ("original", "learned"):
            r = result[item]
            self.assertEqual(r["switched"], r["budget"])
            self.assertEqual(r["switched"], r["better"] + r["worse"] + r["ties"])
            self.assertEqual(r["total"], r["switched"] + r["stayed"] + r["rejected"] + r["unknown"])

    def test_differential(self):
        self.assertEqual(crosscheck(60, models=False, node=False)["ops"], 53)

    def test_cli_cycle_stdlib_only(self):
        def cli(*args, good=True):
            p = subprocess.run(
                [sys.executable, "-S", str(ROOT / "run.py"), *map(str, args)],
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(p.returncode == 0, good, p.stderr)
            return p.stdout

        with TemporaryDirectory() as d:
            dest = Path(d)
            cli("asm", ROOT / "examples/add.tasm", dest / "add.trm")
            cli("disasm", dest / "add.trm", dest / "read.tasm")
            for file in (dest / "read.tasm", dest / "add.trm"):
                obj = json.loads(
                    cli(
                        "run",
                        file,
                        "--exact",
                        "--set",
                        "1=7",
                        "--watch",
                        "2",
                        "--json",
                        "--dump",
                        dest / "output.ram",
                    )
                )
                self.assertEqual(obj["watch"], {"2": 15})
                blob = (dest / "output.ram").read_bytes()
                self.assertEqual(PackedRAM.from_bytes(Format(), 243, blob)[2], 15)
            cli("run", dest / "add.trm", "--budget", "1", good=False)
            cli("run", dest / "read.tasm", "--set", "0=10000", good=False)
        self.assertIn(b"000000+0-", cli("number", "0t+0-"))
