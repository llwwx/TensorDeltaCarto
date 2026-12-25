import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from tensordeltacarto import compare, demo


class V02(unittest.TestCase):
    def test_allowlist(self):
        r = demo("frozen-bug")
        self.assertIn("change_outside_allowlist", [x["type"] for x in r["issues"]])

    def test_group(self):
        r = demo("good")
        g = {x["group"]: x for x in r["groups"]}
        self.assertEqual(g["backbone"]["changed_elements"], 0)
        self.assertEqual(g["head"]["changed_elements"], 1)

    def test_unmatched_allowlist(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.safetensors"
            save_file({"x": torch.zeros(1)}, p)
            self.assertFalse(compare(p, p, allow_change=["typo"])["pass"])
