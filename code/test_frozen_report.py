"""Independent fixtures for held-out completeness, invalid outputs and paired uncertainty."""
import copy
import unittest

import numpy as np

from cost_analysis import quality
from evaluate_frozen_test import routed_label
from frozen_test_report import audit_records, bootstrap, weighted_quality


def fixture():
    cases = [{"complaint_id": str(i), "reference_label": label, "teacher_label": label,
              "input_sha256": "clipped", "full_input_sha256": "full", "teacher_input_tokens": 100,
              "teacher_output_tokens": 1} for i, label in enumerate(("A", "B"))]
    policies = [{"model": model, "policy_id": model + "_gate", "threshold": .9} for model in ("gemma", "bge")]
    p = {"cases": cases, "models": {"gemma": {"n_train": 1000}, "bge": {"n_train": 9000}}, "policies": policies}
    records = []
    for model in ("gemma", "bge"):
        for rep in range(3):
            for case in cases:
                records.append({**case, "model": model, "n_train": p["models"][model]["n_train"], "rep": rep,
                                "split": "test", "student_label": "A", "confidence": .6,
                                **dict(zip(("p_A", "p_B", "p_C", "p_D", "p_E"), (.6, .1, .1, .1, .1))),
                                "pure_seconds": .3, "gated_seconds": .5, "strict_seconds": .2,
                                "preprocess_seconds": .1, "confidence_seconds": .2, "attempts": 1,
                                "raw_attempts": [{"raw_reply": "A", "label": "A"}],
                                "routes": {model + "_gate": {"final_label": case["teacher_label"], "fallback": True}}})
    return p, records


class FrozenReportTests(unittest.TestCase):
    def test_requires_complete_same_ids_in_every_rep(self):
        p, records = fixture()
        self.assertEqual(len(audit_records(records, p)), 6)
        for bad in (records[:-1], [*records, records[0]], [dict(records[0], complaint_id="foreign"), *records[1:]]):
            with self.assertRaisesRegex(ValueError, "cases"):
                audit_records(bad, p)

    def test_rejects_corrupted_reference_probability_timing_or_route(self):
        p, records = fixture()
        for change in ({"reference_label": "E"}, {"p_A": float("nan")}, {"gated_seconds": .1},
                       {"routes": {"gemma_gate": {"final_label": "E", "fallback": True}}}):
            bad = copy.deepcopy(records)
            bad[0].update(change)
            with self.assertRaises(ValueError):
                audit_records(bad, p)

    def test_invalid_predictions_reduce_recall_and_full_cohort_accuracy(self):
        y = np.array([0, 0, 1, 2, 3, 4])
        pred = np.array([0, 5, 1, 2, 3, 4])
        acc, f1 = weighted_quality(y, pred, np.ones((1, 6)))
        self.assertAlmostEqual(acc[0], 5 / 6)
        self.assertAlmostEqual(f1[0], (2 / 3 + 4) / 5)
        self.assertAlmostEqual(f1[0], quality(y, pred, pred)["macro_f1"])

    def test_paired_bootstrap_identical_predictions_have_zero_quality_difference(self):
        y = np.array([0, 1, 2, 3, 4, 0])
        teacher = np.array([0, 1, 2, 3, 4, 5])
        p = {"policy_id": "same", "pred": teacher.copy(), "unit_cost": np.full(6, .001), "fixed_cost_usd": 2.}
        result = bootstrap(y, teacher, [p], np.full(6, .003), repetitions=50, seed=42)
        for r in result:
            if r["metric"].endswith("minus_teacher"):
                self.assertEqual((r["ci_low"], r["ci_high"]), (0., 0.))
            elif r["metric"] == "savings_usd":
                self.assertAlmostEqual(r["ci_low"], r["horizon"] * .002 - 2)
                self.assertAlmostEqual(r["ci_high"], r["horizon"] * .002 - 2)


if __name__ == "__main__":
    unittest.main()
