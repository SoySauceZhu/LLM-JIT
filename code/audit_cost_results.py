"""Independently reconcile generated costs, gates, and archived validation metrics."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def near(actual, expected):
    assert math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-10), (actual, expected)


def main(out):
    cfg = json.loads((out / "assumptions.json").read_text())
    hashes = json.loads((out / "source_sha256.json").read_text())
    for name, digest in hashes.items():
        path = ROOT / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    policies = read(out / "policies.csv")
    by_id = {p["policy_id"]: p for p in policies}
    cases = defaultdict(list)
    for row in read(out / "paired_cases.csv.gz"):
        cases[row["model"], int(row["n_train"])].append(row)
    archive = {}
    for model, path in (("bge", "result/validation/bge-small-en-v1.5-v3-embedding-lr/gate_threshold_metrics.csv"),
                        ("gemma", "result/validation/gemma3-270m-it-v3-cgtf/threshold_metrics.csv")):
        for row in read(ROOT / path):
            if model == "gemma" and row["mode"] != "strict":
                continue
            n = int(row["n_train"]) if model == "bge" else int(row["checkpoint"][1:])
            archive[model, n, float(row["threshold"])] = row
    count = 0
    for policy in policies[1:]:
        key = policy["model"], int(policy["n_train"])
        subset = cases[key]
        assert len(subset) == len({r["complaint_id"] for r in subset}) == 1013
        threshold = float(policy["threshold"])
        t_cost = []
        s_cost = []
        predictions = []
        refs = []
        matched = 0
        fallback = []
        rate = cfg["teacher_input_per_million"] * (1 - cfg["cache_fraction"]) + cfg["teacher_cached_per_million"] * cfg["cache_fraction"]
        for row in subset:
            routed = threshold > 0 and float(row["confidence"]) < threshold
            predicted = row["teacher_label"] if routed else row["student_label"]
            predictions.append(predicted)
            refs.append(row["reference_label"])
            matched += bool(predicted and predicted == row["teacher_label"])
            fallback.append(routed)
            t_cost.append((int(row["input_tokens"]) * rate + int(row["output_tokens"]) * cfg["teacher_output_per_million"]) / 1e6)
            seconds = float(row["student_seconds"]) + (float(row["gate_seconds"]) if threshold > 0 else 0)
            s_cost.append(seconds * cfg["gpu_hourly_usd"] / (3600 * cfg["utilization"]))
        predictions, refs, fallback = np.array(predictions), np.array(refs), np.array(fallback)
        accuracy = float(np.mean(predictions == refs))
        f1s = []
        for label in "ABCDE":
            tp = np.sum((predictions == label) & (refs == label))
            fp = np.sum((predictions == label) & (refs != label))
            fn = np.sum((predictions != label) & (refs == label))
            f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
        near(policy["accuracy"], accuracy)
        near(policy["macro_f1"], np.mean(f1s))
        near(policy["agreement"], matched / len(subset))
        near(policy["fallback_rate"], fallback.mean())
        unit = np.mean(s_cost) + np.mean(np.array(t_cost) * fallback)
        near(policy["policy_unit_cost_usd"], unit)
        near(policy["total_cost_usd"], float(policy["fixed_cost_usd"]) + cfg["horizon"] * unit)
        near(policy["savings_usd"], cfg["horizon"] * np.mean(t_cost) - float(policy["total_cost_usd"]))
        near(policy["expected_errors"], cfg["horizon"] * (1 - accuracy))
        if (*key, threshold) in archive:
            old = archive[*key, threshold]
            near(policy["accuracy"], old["hybrid_accuracy"])
            near(policy["macro_f1"], old["hybrid_macro_f1"])
            near(policy["agreement"], old["hybrid_teacher_agreement_all_cases"])
            near(policy["fallback_rate"], old["teacher_request_rate"])
            count += 1
        margin = np.mean(t_cost) - unit
        if policy["break_even_requests"]:
            k = int(policy["break_even_requests"])
            assert k * margin >= float(policy["fixed_cost_usd"]) - 1e-12
            assert (k - 1) * margin < float(policy["fixed_cost_usd"]) + 1e-12
        else:
            assert margin <= 0
        if fallback.all():
            assert float(policy["total_cost_usd"]) > float(policies[0]["total_cost_usd"])
    for key in cases:
        group = [p for p in policies if (p["model"], int(p["n_train"])) == key]
        assert np.all(np.diff([float(p["fallback_rate"]) for p in group]) >= -1e-12)
        assert np.all(np.diff([float(p["total_cost_usd"]) for p in group]) >= -1e-12)
    for constraint, intervals in json.loads((out / "optimal_intervals.json").read_text()).items():
        for interval in intervals:
            lower, upper = interval["lambda_from_usd"], interval["lambda_to_usd"]
            loss = (lower + upper) / 2 if upper is not None else lower + max(1, lower)
            eligible = [p for p in policies if constraint == "unconstrained" or float(p["macro_f1"]) >= cfg["min_macro_f1"]]
            def benefit(p):
                return float(p["savings_usd"]) + loss * cfg["horizon"] * (float(p["accuracy"]) - float(policies[0]["accuracy"]))
            near(benefit(by_id[interval["policy_id"]]), max(map(benefit, eligible)))
    for target in re.findall(r'\]\(([^)]+)\)', (out / "report.md").read_text()):
        if "://" not in target:
            assert (out / target).exists(), target
    result = {"status": "passed", "policies_recomputed": len(policies) - 1,
              "policies_matching_phase1_archive": count, "source_hashes_verified": len(hashes),
              "checks": ["paired IDs", "reference errors including invalids", "five-class F1", "token-weighted fallback costs",
                         "fixed and variable cost reconciliation", "break-even integer boundaries", "full fallback overhead",
                         "monotone fallback and cost", "optimal-envelope interiors", "report links"]}
    (out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "result/phase-2-cost-analysis")
    main(parser.parse_args().output)
