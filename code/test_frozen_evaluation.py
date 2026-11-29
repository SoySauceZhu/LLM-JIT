"""Safety and accounting contracts for the one-shot held-out evaluation."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from evaluate_frozen_test import HEAD, Ledger, routed_label, validate_head, verify_hashes


class FrozenEvaluationTests(unittest.TestCase):
    def test_gate_equality_retains_student(self):
        self.assertEqual(routed_label("B", .6, "C", .6), ("B", False))
        self.assertEqual(routed_label("B", .5999, "C", .6), ("C", True))

    def test_invalid_outputs_are_not_silently_repaired(self):
        self.assertEqual(routed_label("", .99, "C", .6), ("", False))
        self.assertEqual(routed_label("B", .2, "", .6), ("", True))

    def test_bad_confidence_fails_closed(self):
        for c in (float("nan"), float("inf"), -1, 1.1):
            with self.assertRaises(ValueError):
                routed_label("A", c, "B", .6)

    def test_resume_preserves_attempt_and_blocks_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ledger.sqlite"
            ledger = Ledger(path, "frozen")
            ledger.put("gemma", 0, "123", "attempt0", {"label": "", "seconds": .2})
            ledger.db.close()
            resumed = Ledger(path, "frozen")
            self.assertEqual(resumed.get("gemma", 0, "123", "attempt0")["seconds"], .2)
            self.assertIsNone(resumed.get("gemma", 0, "123", "complete"))
            with self.assertRaises(sqlite3.IntegrityError):
                resumed.put("gemma", 0, "123", "attempt0", {"label": "B"})
            resumed.db.close()
            with self.assertRaisesRegex(ValueError, "protocol mismatch"):
                Ledger(path, "changed")

    def test_head_shape_revision_and_training_prefix_are_frozen(self):
        head = json.loads(HEAD.read_text())
        validate_head(head)
        for key, value in (("n_train", 100), ("embedding_revision", "latest"), ("coef", [[0]])):
            bad = dict(head, **{key: value})
            with self.assertRaises(ValueError):
                validate_head(bad)

    def test_source_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "source"
            path.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Frozen source"):
                verify_hashes({str(path): "0" * 64})


if __name__ == "__main__":
    unittest.main()
