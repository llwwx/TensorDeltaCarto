import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from tensordeltacarto import compare, demo


class Coordinates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = Path(tmp.name) / "a", Path(tmp.name) / "b"

    def changes(self, tensors, limit=3, chunk=16):
        save_file({k: torch.zeros_like(v) for k, v in tensors.items()}, self.a)
        save_file(tensors, self.b)
        return compare(self.a, self.b, top_changes=limit, max_chunk=chunk)["top_changes"]

    def test_demo_protected_weight(self):
        peaks = demo("frozen-bug", top_changes=2)["top_changes"]
        self.assertEqual(
            peaks[0],
            dict(tensor="backbone.weight", index=[1, 1], before=5.0, after=5.5, absolute_delta=0.5),
        )
        self.assertEqual(peaks[1]["index"], [0, 0])

    def test_block_sizes_and_ties_across_tensors(self):
        values = {"b": torch.ones((4, 2)), "a": -torch.ones((4, 2))}
        peaks = self.changes(values, limit=5, chunk=2)
        self.assertEqual(peaks, self.changes(values, limit=5, chunk=8))
        self.assertEqual(
            [(x["tensor"], x["index"]) for x in peaks], [("a", [i // 2, i % 2]) for i in range(5)]
        )

    def test_high_rank_and_scalar(self):
        v = torch.zeros((4, 2, 2))
        v[3, 0, 1] = -9
        changes = self.changes({"a": v, "s": torch.tensor(4.0)}, chunk=4)
        self.assertEqual([x["index"] for x in changes], [[3, 0, 1], []])
        self.assertEqual(changes[0]["after"], -9)

    def test_nonfinite_last_block_discards_partial_peaks(self):
        result = self.changes(
            {"bad": torch.tensor([100.0, float("nan")]), "good": torch.tensor([1.0])}, chunk=1
        )
        self.assertEqual([p["tensor"] for p in result], ["good"])

    def test_no_change_unsupported_and_empty(self):
        self.assertEqual(
            self.changes({"z": torch.zeros(3), "empty": torch.empty(1, 0), "i": torch.tensor(1)}),
            [],
        )

    def test_limit_validation(self):
        for n in (True, -1, 101, 1.5):
            with self.assertRaises(ValueError):
                compare(self.a, self.b, top_changes=n)
