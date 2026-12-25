"""Exercise the checkout as users do and compare both controls with their reports."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from tensordeltacarto import compare

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "examples" / (name + ".json")).read_text(encoding="utf8"))


def run_cli(*args):
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
    )


class TestContract(unittest.TestCase):
    def test_direct_and_module_version(self):
        for command in (["tensordeltacarto.py"], ["-m", "tensordeltacarto"]):
            p = run_cli(*command, "--version")
            self.assertEqual((p.returncode, p.stdout.strip()), (0, "tensordeltacarto 0.2.1"))

    def test_cli_and_saved_reports(self):
        cases = [
            (["--demo", "good"], "safe-report", 0, "PASS  tensors=2  changes=1  issues=0"),
            (
                ["--demo", "frozen-bug"],
                "broken-report",
                1,
                "REVIEW  tensors=2  changes=2  issues=2",
            ),
        ]
        for arguments, report_name, code, summary in cases:
            with self.subTest(arguments=arguments):
                obj = run_cli("-m", "tensordeltacarto", *arguments, "--json")
                self.assertEqual(obj.returncode, code, obj.stderr)
                got, expected = json.loads(obj.stdout), load(report_name)

                self.assertEqual(got, expected)
                report = run_cli("tensordeltacarto.py", *arguments, "--summary")
                self.assertEqual(report.returncode, code, report.stderr)
                self.assertEqual(report.stdout.strip(), summary)
                for suffix in ("", ".zh-CN"):
                    self.assertIn(
                        summary, (ROOT / f"assets/demo{suffix}.svg").read_text(encoding="utf8")
                    )

    def test_ambiguous_output_mode(self):
        p = run_cli("-m", "tensordeltacarto", *["--demo", "good"], "--summary", "--json")
        self.assertEqual(p.returncode, 2)
        self.assertIn("--summary", p.stderr)


class TestTensorAccounting(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = [Path(tmp.name) / n for n in ("a", "b")]

    def test_chunk_invariance_and_zero_norm(self):
        save_file({"block.w": torch.zeros(4, 2), "bias": torch.tensor(1.0)}, self.a)
        save_file(
            {
                "block.w": torch.arange(8, dtype=torch.float32).reshape(4, 2),
                "bias": torch.tensor(3.0),
            },
            self.b,
        )
        report = compare(self.a, self.b, max_chunk=2)
        self.assertEqual(report, compare(self.a, self.b, max_chunk=8))
        bias, w = report["tensors"]
        self.assertEqual(bias["relative_l2"], 2.0)
        self.assertIsNone(w["relative_l2"])
        self.assertEqual(w["changed"], 7)
        self.assertAlmostEqual(w["rms"], (140 / 8) ** 0.5)
        with self.assertRaisesRegex(ValueError, "row exceeds"):
            compare(self.a, self.b, max_chunk=1)

    def test_unmeasured_does_not_mean_unchanged(self):
        save_file(
            {"g.old": torch.ones(1), "g.int": torch.tensor([1]), "g.w": torch.ones(1)}, self.a
        )
        save_file(
            {"g.new": torch.ones(1), "g.int": torch.tensor([1]), "g.w": torch.ones(1).double()},
            self.b,
        )
        r = compare(self.a, self.b)
        self.assertEqual(
            {x["type"] for x in r["issues"]},
            {"added", "missing", "unsupported_dtype", "shape_or_dtype_changed"},
        )
        self.assertEqual(r["groups"][0]["unmeasured_tensors"], 4)
        self.assertEqual(r["groups"][0]["measured_elements"], 0)

    def test_invalid_limits_and_prefixes(self):
        for kwargs in (
            {"protect": [""]},
            {"protect": "w"},
            {"allow_change": "w"},
            {"allow_change": [None]},
            {"max_chunk": 0},
            {"max_chunk": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                compare(self.a, self.b, **kwargs)

    def test_prefix_generator_is_reusable(self):
        save_file({"x": torch.zeros(1)}, self.a)
        save_file({"x": torch.ones(1)}, self.b)
        r = compare(self.a, self.b, protect=iter(["x"]))
        self.assertEqual(r["issues"], [{"tensor": "x", "type": "protected_changed"}])

    def test_empty_tensor_and_file_arguments(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout

        from tensordeltacarto import main

        save_file({"block.w": torch.empty(2, 0)}, self.a)
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main([str(self.a), str(self.a), "--protect", "block."]), 0)
        row = json.loads(out.getvalue())["tensors"][0]
        self.assertEqual((row["elements"], row["rms"]), (0, 0.0))
        for args in ([], [str(self.a)], ["--demo", "good", "--protect", "block."]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()):
                self.assertEqual(main(args), 2)

    def test_layered_interfaces(self):
        import io
        from contextlib import redirect_stdout

        from tensordeltacarto import main

        args = ["--demo", "good"]
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main(args), 0)
        self.assertTrue(json.loads(stream.getvalue())["pass"])
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main([*args, "--summary"]), 0)
        self.assertTrue(stream.getvalue().startswith("PASS  "))
