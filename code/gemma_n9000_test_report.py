"""Audit the supplemental GPU ledger and export comparative Test metrics and costs."""

import argparse
from contextlib import closing
import csv
import gzip
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from cost_analysis import economics, encode, quality, save_csv, unit_teacher
from evaluate_frozen_test import OUT as ORIGINAL, PHASE2, csv_rows, file_sha256, load_protocol, write_json
from evaluate_gemma_n9000_test import GATED_ID, GATE, OUT, PURE_ID
from frozen_test_report import audit_records


DISPLAY = {
    "teacher": "Always DeepSeek", PURE_ID: "Gemma 3 n9000 pure", GATED_ID: "Gemma 3 n9000 / 0.92",
    "gemma_quality": "Gemma 3 n1000 / 0.96", "bge_pure": "BGE + LR n9000 pure",
    "bge_cost": "BGE + LR n9000 / 0.60", "bge_balanced": "BGE + LR n9000 / 0.68",
}


def load_measurements(out, protocol):
    with closing(sqlite3.connect((out / "run.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("Supplemental inference ledger failed the SQLite integrity check")
        if db.execute("SELECT value FROM meta WHERE key='protocol_sha256'").fetchone() != (
                file_sha256(out / "protocol.json"),):
            raise ValueError("Supplemental inference ledger belongs to a different protocol")
        records = [json.loads(row[0]) for row in db.execute("SELECT payload FROM records WHERE stage='complete'")]
        sessions = [{"model": model, "rep": rep, **json.loads(payload)} for model, rep, payload in db.execute(
            "SELECT model,rep,payload FROM sessions ORDER BY id")]
    if {s["rep"] for s in sessions if s["model"] == "gemma" and s["gpu"] == protocol["execution"]["gpu"]} != set(range(3)):
        raise ValueError("Missing CUDA timing session")
    original = load_protocol(ORIGINAL)
    if protocol["cases"] != original["cases"] or protocol["cost"] != original["cost"]:
        raise ValueError("Supplement differs from the original Test cohort or prices")
    predictions_path = ORIGINAL / "predictions.jsonl.gz"
    hashes = json.loads((ORIGINAL / "artifact_sha256.json").read_text())
    if file_sha256(predictions_path) != hashes[predictions_path.name]:
        raise ValueError("Original BGE ledger export differs from its archive")
    with gzip.open(predictions_path, "rt", encoding="utf-8") as file:
        bge = [row for line in file if (row := json.loads(line))["model"] == "bge"]
    # Use the original auditor with the original BGE records and the new Gemma records.
    grouped = audit_records(records + bge, {**protocol, "models": {**original["models"], **protocol["models"]},
                            "policies": protocol["policies"] + [p for p in original["policies"] if p["model"] == "bge"]})
    return [grouped["gemma", rep] for rep in range(3)], sessions


def analyze_policies(runs, protocol):
    rows = runs[0]
    y = encode([r["reference_label"] for r in rows])
    teacher = encode([r["teacher_label"] for r in rows])
    student = encode([r["student_label"] for r in rows])
    teacher_cost = unit_teacher([r["teacher_input_tokens"] for r in rows],
                                [r["teacher_output_tokens"] for r in rows], protocol["cost"])
    train = next(r for r in csv_rows(PHASE2 / "training_costs.csv") if (r["model"], r["n_train"]) == ("gemma", "9000"))
    metrics, costs, routing = {}, {}, []
    for ident, mode, threshold in ((PURE_ID, "pure", None), (GATED_ID, "gated", GATE)):
        fallback = np.array([r["confidence"] < threshold for r in rows]) if threshold is not None else np.zeros(len(y), dtype=bool)
        prediction = np.where(fallback, teacher, student)
        q = quality(y, prediction, teacher)
        if not math.isclose(q["accuracy"], accuracy_score(y, prediction)) or not math.isclose(
                q["macro_f1"], f1_score(y, prediction, labels=list(range(5)), average="macro", zero_division=0)):
            raise ValueError("Independent classification score mismatch")
        corrected = int((fallback & (student != y) & (prediction == y)).sum())
        introduced = int((fallback & (student == y) & (prediction != y)).sum())
        correct = int((prediction == y).sum())
        if correct != (student == y).sum() + corrected - introduced:
            raise ValueError("Fallback corrections do not reconcile")
        latency = np.array([[r[f"{mode}_seconds"] for r in run] for run in runs]).mean(axis=0)
        fixed = float(train["fixed_seconds"]) + (float(train["gate_validation_seconds"]) if threshold is not None else 0)
        econ = economics(fixed, latency, fallback * teacher_cost, teacher_cost, protocol["cost"])
        unit = latency * protocol["cost"]["gpu_hourly_usd"] / (3600 * protocol["cost"]["utilization"]) + fallback * teacher_cost
        if not math.isclose(econ["policy_unit_cost_usd"], float(unit.mean()), abs_tol=1e-12):
            raise ValueError("Per-request costs do not reconcile")
        k = econ["break_even_requests"]
        margin = econ["marginal_saving_usd"]
        if k is not None and not (k - 1) * margin < econ["fixed_cost_usd"] <= k * margin:
            raise ValueError("Invalid break-even boundary")
        metrics[ident] = {
            "policy_id": ident, "model": "gemma", "n_train": 9000, "threshold": threshold, **q,
            "correct": correct, "errors": len(y) - correct, "invalid": int((prediction >= 5).sum()),
            "fallback_count": int(fallback.sum()), "fallback_rate": float(fallback.mean()),
            "corrected_by_fallback": corrected, "introduced_by_fallback": introduced,
            "fallback_same_label": int((fallback & (student == teacher)).sum()),
        }
        costs[ident] = econ
        for row, is_fallback, is_correct, seconds, tc, uc in zip(
                rows, fallback, prediction == y, latency, teacher_cost, unit, strict=True):
            routing.append({"policy_id": ident, **{k: row[k] for k in ("complaint_id", "reference_label", "teacher_label",
                            "student_label", "confidence")}, "fallback": bool(is_fallback),
                            "final_label": row["teacher_label"] if is_fallback else row["student_label"],
                            "correct": bool(is_correct), "student_seconds_mean": float(seconds),
                            "archived_teacher_cost_usd": float(tc), "online_cost_usd": float(uc)})
    return metrics, costs, routing, float(teacher_cost.mean())


def comparison(protocol, metrics, costs, teacher_unit):
    metrics.update({r["policy_id"]: r for r in csv_rows(ORIGINAL / "metrics.csv")
                    if r["policy_id"] in DISPLAY and r["policy_id"] not in metrics})
    costs.update({r["policy_id"]: r for r in csv_rows(ORIGINAL / "costs.csv")
                  if r["horizon"] == "5000" and r["policy_id"] in DISPLAY and r["policy_id"] not in costs})
    acc_teacher = float(metrics["teacher"]["accuracy"])
    if not math.isclose(teacher_unit, float(costs["teacher"]["policy_unit_cost_usd"]), abs_tol=1e-14):
        raise ValueError("Teacher unit cost differs from original Test")
    compare, benefits, curves = [], [], []
    for ident, name in DISPLAY.items():
        m, e = metrics[ident], costs[ident]
        unit, fixed = float(e["policy_unit_cost_usd"]), float(e["fixed_cost_usd"])
        accuracy = float(m["accuracy"])
        row = {"policy_id": ident, "configuration": name, "test_accuracy": accuracy, "teacher_agreement": float(m["agreement"]),
               "macro_f1": float(m["macro_f1"]), "correct": int(m["correct"]), "teacher_calls": int(m["fallback_count"]),
               "fallback_rate": float(m["fallback_rate"]), "corrected_by_fallback": int(m["corrected_by_fallback"]),
               "introduced_by_fallback": int(m["introduced_by_fallback"]), "fixed_cost_usd": fixed,
               "student_unit_cost_usd": float(e["student_unit_cost_usd"]),
               "fallback_unit_cost_usd": float(e["fallback_unit_cost_usd"]), "online_unit_cost_usd": unit,
               "break_even_requests": e["break_even_requests"], "online_cost_percent_of_teacher": 100 * unit / teacher_unit}
        for horizon in protocol["analysis"]["horizons"]:
            total = fixed + horizon * unit
            savings = horizon * teacher_unit - total
            row[f"cost_{horizon}_usd"] = total
            row[f"savings_{horizon}_percent"] = 100 * savings / (horizon * teacher_unit)
            extra = horizon * (acc_teacher - accuracy)
            for loss in protocol["analysis"]["error_cost_usd"]:
                benefits.append({"policy_id": ident, "horizon": horizon, "error_cost_usd": loss, "compute_savings_usd": savings,
                                 "extra_errors_vs_teacher": extra, "net_benefit_usd": savings - loss * extra})
        k = int(e["break_even_requests"]) if e["break_even_requests"] else None
        points = set(range(0, 10001, 100)) | {20, 23, 25, 50, *protocol["analysis"]["horizons"]}
        if k is not None:
            points.update((max(0, k - 1), k))
        for requests in sorted(points):
            curves.append({"policy_id": ident, "future_requests": requests,
                           "net_compute_saving_usd": requests * (teacher_unit - unit) - fixed})
        compare.append(row)
    return compare, benefits, curves


def analyze(out):
    protocol = load_protocol(out)
    runs, sessions = load_measurements(out, protocol)
    metrics, costs, routes, teacher_unit = analyze_policies(runs, protocol)
    compare, benefits, curves = comparison(protocol, metrics.copy(), costs.copy(), teacher_unit)
    prior = ORIGINAL.parent / "test-expanded/runs/gemma3-270m-it_v3_n9000"
    if json.loads((prior / "config.json").read_text())["lora_adapter"] != protocol["adapter_sha256"]:
        raise ValueError("Prior pure Test used a different adapter")
    with gzip.open(prior / "predictions.csv.gz", "rt", encoding="utf-8") as file:
        prior_labels = {r["complaint_id"]: r["student_label"] for r in csv.DictReader(file)}
    if set(prior_labels) != {r["complaint_id"] for r in runs[0]}:
        raise ValueError("Prior pure Test covered a different cohort")
    parity = [{"rep": rep,
               "label_changes_vs_rep0": sum(a["student_label"] != b["student_label"] for a, b in zip(runs[0], run, strict=True)),
               "route_changes_vs_rep0": sum(a["routes"][GATED_ID] != b["routes"][GATED_ID]
                                           for a, b in zip(runs[0], run, strict=True)),
               "max_confidence_difference": max(abs(a["confidence"] - b["confidence"]) for a, b in zip(runs[0], run, strict=True))}
              for rep, run in enumerate(runs)]
    timing = [{"rep": rep, "requests": len(run),
               **{key: float(np.mean([r[key] for r in run])) for key in
                  ("preprocess_seconds", "strict_seconds", "confidence_seconds", "pure_seconds", "gated_seconds")}}
              for rep, run in enumerate(runs)]
    audit = {"test_cases": len(runs[0]), "gpu": protocol["execution"]["gpu"], "complete_predictions": sum(map(len, runs)),
             "repetitions": len(runs), "quality_rep": 0, "threshold": GATE,
             "prior_pure_label_changes": sum(r["student_label"] != prior_labels[r["complaint_id"]] for r in runs[0]),
             "protocol_sha256": file_sha256(out / "protocol.json"), "ledger_sha256": file_sha256(out / "run.sqlite"),
             "report_code_sha256": file_sha256(Path(__file__)), "repetition_parity": parity}
    for name, values in (("metrics.csv", list(metrics.values())), ("routing.csv.gz", routes), ("timing.csv", timing),
                         ("sessions.csv", sessions), ("comparison.csv", compare), ("net_benefit.csv", benefits),
                         ("payback_curves.csv", curves)):
        save_csv(out / name, values)
    write_json(out / "audit.json", audit)
    print(json.dumps({"comparison": compare, "metrics": metrics, "audit": audit}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    analyze(parser.parse_args().output)
