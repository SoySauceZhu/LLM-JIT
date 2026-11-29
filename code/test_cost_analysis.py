"""Economic boundary checks independent of the archived experiment's answers."""

import unittest

import numpy as np

from cost_analysis import economics, quality, unit_teacher, upper_envelope, build_policies


class CostAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"gpu_hourly_usd": 3600., "utilization": 1., "horizon": 10,
                    "teacher_input_per_million": 1e6, "teacher_cached_per_million": 1e5,
                    "teacher_output_per_million": 2e6, "cache_fraction": 0.}

    def test_payback_includes_fixed_cost_and_rounds_up(self):
        result = economics(5., np.array([1., 1.]), np.zeros(2), np.array([3., 3.]), self.cfg)
        self.assertEqual(result["break_even_requests"], 3)
        self.assertEqual(result["total_cost_usd"], 15.)
        self.assertEqual(result["savings_usd"], 15.)
        self.assertEqual(result["savings_percent"], 50.)

    def test_no_payback_and_idle_time(self):
        result = economics(5., [1.], [0.], [3.], {**self.cfg, "utilization": .25})
        self.assertIsNone(result["break_even_requests"])
        self.assertEqual(result["fixed_cost_usd"], 5.)
        self.assertEqual(result["student_unit_cost_usd"], 4.)

    def test_full_fallback_is_more_expensive_than_direct_teacher(self):
        result = economics(5., [1.], [3.], [3.], self.cfg)
        self.assertEqual(result["savings_usd"], -15.)
        self.assertLess(result["max_profitable_gpu_hourly_usd"], 1e-12)

    def test_cache_changes_only_input_rate(self):
        result = unit_teacher(np.array([10, 100]), np.array([2, 3]), {**self.cfg, "cache_fraction": .5})
        np.testing.assert_allclose(result, [9.5, 61.])

    def test_invalid_predictions_count_as_error_not_agreement(self):
        y = np.array([0, 1, 2, 3, 4])
        p = np.array([0, 1, 2, 3, 5])
        result = quality(y, p, p)
        self.assertEqual(result["accuracy"], .8)
        self.assertEqual(result["macro_f1"], .8)
        self.assertEqual(result["agreement"], .8)

    def test_envelope_crossings_and_quality_constraint(self):
        policies = [
            {"policy_id": "cheap", "savings_usd": 10., "accuracy": .6, "macro_f1": .5},
            {"policy_id": "middle", "savings_usd": 6., "accuracy": .7, "macro_f1": .7},
            {"policy_id": "teacher", "savings_usd": 0., "accuracy": .8, "macro_f1": .8},
            {"policy_id": "dominated", "savings_usd": 5., "accuracy": .7, "macro_f1": .7},
        ]
        result = upper_envelope(policies, 100, .8)
        self.assertEqual([r["policy_id"] for r in result], ["cheap", "middle", "teacher"])
        self.assertAlmostEqual(result[0]["lambda_to_usd"], .4)
        self.assertAlmostEqual(result[1]["lambda_to_usd"], .6)
        constrained = upper_envelope(policies, 100, .8, .65)
        self.assertEqual(constrained[0]["policy_id"], "middle")
        self.assertEqual(constrained[0]["lambda_from_usd"], 0)

    def test_gate_ties_retained_and_expensive_request_costs_selected(self):
        model = {"model": "gemma", "n_train": 100, "confidence": np.array([.5, .7]),
                 "prediction": np.array([0, 1]), "base_seconds": np.array([1., 1.]),
                 "gate_seconds": np.array([.2, .2]), "fixed_seconds": 2., "gate_validation_seconds": .4,
                 "history_input_tokens": 0, "history_output_tokens": 0}
        policies, arrays = build_policies([model], np.array([0, 1]), np.array([1, 1]),
                                         np.array([100., 1.]), np.array([0., 0.]), self.cfg)
        at_tie = next(p for p in policies if p["threshold"] == .5)
        above = next(p for p in policies if p["threshold"] == .6)
        self.assertEqual(at_tie["fallback_rate"], 0)
        self.assertEqual(above["fallback_rate"], .5)
        self.assertEqual(above["fallback_unit_cost_usd"], 50.)
        # The Teacher reverses a correct Student answer; higher threshold hurts accuracy here.
        self.assertEqual(at_tie["accuracy"], 1.)
        self.assertEqual(above["accuracy"], .5)
        self.assertAlmostEqual(above["fixed_cost_usd"], 2.4)
        self.assertAlmostEqual(above["student_unit_cost_usd"], 1.2)


if __name__ == "__main__":
    unittest.main()
