import unittest, tempfile
from pathlib import Path
import torch
from safetensors.torch import save_file
from tensordeltacarto import demo, compare


class Test(unittest.TestCase):
    def test_good(self):
        self.assertTrue(demo("good")["pass"])

    def test_bug(self):
        self.assertIn(
            "protected_changed", [x["type"] for x in demo("frozen-bug")["issues"]]
        )

    def test_metric(self):
        self.assertEqual(
            next(x for x in demo("good")["tensors"] if x["tensor"] == "head.weight")[
                "max_abs"
            ],
            0.25,
        )

    def test_shape(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            save_file({"x": torch.zeros(2)}, a)
            save_file({"x": torch.zeros(3)}, b)
            self.assertFalse(compare(a, b)["pass"])

    def test_nonfinite(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            save_file({"x": torch.zeros(2)}, a)
            save_file({"x": torch.tensor([0.0, float("nan")])}, b)
            self.assertFalse(compare(a, b)["pass"])

    def test_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "a"
            save_file({"x": torch.zeros(2)}, a)
            self.assertFalse(compare(a, a, ["y"])["pass"])
