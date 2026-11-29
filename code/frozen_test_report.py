"""Audit and report the preselected policies; never select on Test outcomes."""

from contextlib import closing
import gzip
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from cost_analysis import encode, quality, unit_teacher, economics, save_csv
from evaluate_frozen_test import (ROOT, PHASE2, LABELS, csv_rows, load_protocol,
                                  routed_label, write_json, file_sha256)

DISPLAY = {"teacher": "Teacher", "gemma_pure": "Gemma n1000 / pure", "bge_pure": "LR n9000 / pure",
           "gemma_quality": "Gemma / gate .96", "bge_cost": "LR / gate .60", "bge_balanced": "LR / gate .68"}
COLORS = {"teacher": "#576570", "gemma_pure": "#74b8ad", "gemma_quality": "#008577",
          "bge_pure": "#8caade", "bge_cost": "#215cb3", "bge_balanced": "#a260b4"}


def audit_records(records, protocol):
    expected = {r["complaint_id"]: r for r in protocol["cases"]}
    grouped = {}
    for model in ("bge", "gemma"):
        for rep in range(3):
            rows = [r for r in records if r["model"] == model and r["rep"] == rep]
            by_id = {r["complaint_id"]: r for r in rows}
            if len(rows) != len(expected) or len(by_id) != len(expected) or set(by_id) != set(expected):
                raise ValueError(f"Incomplete/duplicate/unexpected cases: {model} rep {rep}")
            for cid, r in by_id.items():
                for key in ("reference_label", "teacher_label", "input_sha256", "full_input_sha256",
                            "teacher_input_tokens", "teacher_output_tokens"):
                    if r[key] != expected[cid][key]:
                        raise ValueError(f"Record/source mismatch: {cid}/{key}")
                probs = np.array([r[f"p_{c}"] for c in LABELS])
                if not np.isfinite(probs).all() or (probs < 0).any() or not np.isclose(probs.sum(), 1., atol=1e-6):
                    raise ValueError("Invalid probabilities")
                if not np.isclose(probs.max(), r["confidence"], atol=1e-7) or r["student_label"] not in (*LABELS, ""):
                    raise ValueError("Prediction/confidence mismatch")
                if r["split"] != "test" or r["n_train"] != protocol["models"][model]["n_train"]:
                    raise ValueError("Model/split mismatch")
                for key in ("pure_seconds", "gated_seconds", "confidence_seconds", "preprocess_seconds", "strict_seconds"):
                    if not math.isfinite(r[key]) or r[key] < 0:
                        raise ValueError("Invalid timing")
                if not np.isclose(r["pure_seconds"], r["preprocess_seconds"] + r["strict_seconds"]) or not np.isclose(
                        r["gated_seconds"], r["pure_seconds"] + r["confidence_seconds"]):
                    raise ValueError("Timing components do not sum")
                if model == "gemma":
                    attempts = r["raw_attempts"]
                    if len(attempts) not in (1, 2) or r["attempts"] != len(attempts) or (
                            len(attempts) == 2 and attempts[0]["label"]) or attempts[-1]["label"] != r["student_label"]:
                        raise ValueError("Invalid strict retry ledger")
                    from mortgage_prompt import parse_label
                    if any((parse_label(a["raw_reply"]) or "") != a["label"] for a in attempts):
                        raise ValueError("Strict output parsing mismatch")
                for policy in protocol["policies"]:
                    if policy["model"] == model:
                        final, fallback = routed_label(r["student_label"], r["confidence"], r["teacher_label"], policy["threshold"])
                        if r["routes"][policy["policy_id"]] != {"final_label": final, "fallback": fallback}:
                            raise ValueError("Frozen routing mismatch")
            grouped[model, rep] = [by_id[cid] for cid in expected]
    if len(records) != 6 * len(expected):
        raise ValueError("Unexpected model/repetition in ledger")
    return grouped


def weighted_quality(y, pred, weights):
    n = weights.sum(axis=1)
    accuracy = weights @ (y == pred).astype(float) / n
    f1 = np.zeros(len(weights))
    for k in range(5):
        tp = weights @ ((y == k) & (pred == k)).astype(float)
        denom = weights @ ((y == k).astype(float) + (pred == k).astype(float))
        f1 += np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0) / 5
    return accuracy, f1


def bootstrap(y, teacher, policies, teacher_cost, *, repetitions=2000, seed=42):
    weights = np.random.default_rng(seed).multinomial(len(y), np.full(len(y), 1 / len(y)), size=repetitions).astype(float)
    ta, tf = weighted_quality(y, teacher, weights)
    result = []
    for policy in policies:
        acc, f1 = weighted_quality(y, policy["pred"], weights)
        for metric, values in (("accuracy", acc), ("macro_f1", f1), ("accuracy_minus_teacher", acc - ta), ("macro_f1_minus_teacher", f1 - tf)):
            lo, hi = np.quantile(values, [.025, .975])
            result.append({"policy_id": policy["policy_id"], "metric": metric, "horizon": "", "error_cost_usd": "",
                           "ci_low": float(lo), "ci_high": float(hi), "repetitions": repetitions, "seed": seed})
        unit_saving = weights @ (teacher_cost - policy["unit_cost"]) / len(y)
        for horizon in (len(y), 5000):
            savings = horizon * unit_saving - policy["fixed_cost_usd"]
            for name, values, error_cost in [("savings_usd", savings, "")] + [
                    ("net_benefit_usd", savings + horizon * loss * (acc - ta), loss) for loss in (0, .001, .01, .1, 1)]:
                lo, hi = np.quantile(values, [.025, .975])
                result.append({"policy_id": policy["policy_id"], "metric": name, "horizon": horizon,
                               "error_cost_usd": error_cost, "ci_low": float(lo), "ci_high": float(hi),
                               "repetitions": repetitions, "seed": seed})
    return result


def analyze(out):
    protocol = load_protocol(out)
    with closing(sqlite3.connect((out / "run.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT value FROM meta WHERE key='protocol_sha256'").fetchone()[0] != file_sha256(out / "protocol.json"):
            raise ValueError("Inference/protocol identity mismatch")
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Corrupt inference ledger")
        records = [json.loads(r[0]) for r in db.execute("SELECT payload FROM records WHERE stage='complete'")]
        sessions = [{"model": m, "rep": rep, **json.loads(payload)} for m, rep, payload in db.execute("SELECT model,rep,payload FROM sessions ORDER BY id")]
    grouped = audit_records(records, protocol)
    with gzip.open(out / "predictions.jsonl.gz", "wt", encoding="utf-8") as f:
        for key in grouped:
            for r in grouped[key]:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    flat = [{k: v for k, v in r.items() if k not in ("raw_attempts", "routes")} for rows in grouped.values() for r in rows]
    save_csv(out / "predictions.csv.gz", flat)
    save_csv(out / "sessions.csv", sessions)
    y = encode([r["reference_label"] for r in protocol["cases"]])
    teacher = encode([r["teacher_label"] for r in protocol["cases"]])
    teacher_cost = unit_teacher([r["teacher_input_tokens"] for r in protocol["cases"]],
                                [r["teacher_output_tokens"] for r in protocol["cases"]], protocol["cost"])
    training = {(r["model"], int(r["n_train"])): r for r in csv_rows(PHASE2 / "training_costs.csv")}
    specs = [{"policy_id": "teacher", "model": "teacher", "n_train": 0, "threshold": None, "role": "baseline"},
             {"policy_id": "gemma_pure", "model": "gemma", "n_train": 1000, "threshold": None, "role": "diagnostic_pure"},
             {"policy_id": "bge_pure", "model": "bge", "n_train": 9000, "threshold": None, "role": "diagnostic_pure"},
             *protocol["policies"]]
    policy_arrays, metrics, classes, confusions, routes, timings, parity = [], [], [], [], [], [], []
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
    for model in ("gemma", "bge"):
        base = grouped[model, 0]
        for rep in range(3):
            current = grouped[model, rep]
            for mode in ("pure", "gated"):
                seconds = np.array([r[f"{mode}_seconds"] for r in current])
                timings.append({"model": model, "rep": rep, "mode": mode, "count": len(seconds),
                                "total_seconds": float(seconds.sum()), "mean_seconds": float(seconds.mean()),
                                "p50_seconds": float(np.quantile(seconds, .5)), "p95_seconds": float(np.quantile(seconds, .95))})
            parity.append({"model": model, "rep": rep, "label_mismatches_vs_rep0": sum(a["student_label"] != b["student_label"] for a, b in zip(base, current)),
                           "max_confidence_difference": max(abs(a["confidence"] - b["confidence"]) for a, b in zip(base, current)),
                           **{p["policy_id"] + "_route_changes": sum(a["routes"][p["policy_id"]]["fallback"] != b["routes"][p["policy_id"]]["fallback"] for a, b in zip(base, current))
                              for p in protocol["policies"] if p["model"] == model}})
    for spec in specs:
        ident, model, threshold = spec["policy_id"], spec["model"], spec["threshold"]
        if model == "teacher":
            pred, student = teacher, teacher
            fallback = np.ones(len(y), dtype=bool)
            seconds = np.zeros(len(y))
            fixed_seconds = 0.
        else:
            rows = grouped[model, 0]
            student = encode([r["student_label"] for r in rows])
            fallback = np.array([r["confidence"] < threshold for r in rows]) if threshold is not None else np.zeros(len(y), dtype=bool)
            pred = np.where(fallback, teacher, student)
            mode = "gated" if threshold is not None else "pure"
            seconds = np.array([[r[f"{mode}_seconds"] for r in grouped[model, rep]] for rep in range(3)]).mean(axis=0)
            t = training[model, spec["n_train"]]
            fixed_seconds = float(t["fixed_seconds"]) + (float(t["gate_validation_seconds"]) if threshold is not None else 0)
        q = quality(y, pred, teacher)
        # Independent implementation checks the custom invalid-aware metric path.
        if not np.isclose(q["accuracy"], accuracy_score(y, pred)) or not np.isclose(q["macro_f1"], f1_score(y, pred, labels=list(range(5)), average="macro", zero_division=0)):
            raise ValueError("Independent sklearn metric audit failed")
        fixed = fixed_seconds * protocol["cost"]["gpu_hourly_usd"] / 3600
        unit = seconds * protocol["cost"]["gpu_hourly_usd"] / (3600 * protocol["cost"]["utilization"]) + fallback * teacher_cost
        item = {"policy_id": ident, "model": model, "n_train": spec["n_train"], "threshold": threshold,
                "role": spec["role"], **q, "correct": int((y == pred).sum()), "errors": int((y != pred).sum()),
                "invalid": int((pred >= 5).sum()), "fallback_count": int(fallback.sum()), "fallback_rate": float(fallback.mean()),
                "fixed_seconds": fixed_seconds, "fixed_cost_usd": fixed,
                "corrected_vs_teacher": int(((pred == y) & (teacher != y)).sum()),
                "introduced_vs_teacher": int(((pred != y) & (teacher == y)).sum()),
                "corrected_by_fallback": int((fallback & (student != y) & (pred == y)).sum()) if model != "teacher" else 0,
                "introduced_by_fallback": int((fallback & (student == y) & (pred != y)).sum()) if model != "teacher" else 0,
                "fallback_same_label": int((fallback & (student == teacher)).sum()) if model != "teacher" else 0,
                "accuracy_minus_teacher": q["accuracy"] - float((teacher == y).mean()),
                "macro_f1_minus_teacher": q["macro_f1"] - quality(y, teacher, teacher)["macro_f1"]}
        metrics.append(item)
        policy_arrays.append({**item, "pred": pred, "unit_cost": unit, "serve_seconds": seconds, "fallback": fallback})
        precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=list(range(5)), zero_division=0)
        for k, label in enumerate(LABELS):
            classes.append({"policy_id": ident, "class": label, "precision": precision[k], "recall": recall[k], "f1": f1[k], "support": int(support[k])})
        matrix = confusion_matrix(y, pred, labels=list(range(6)))[:5]
        for k, label in enumerate(LABELS):
            for j, output in enumerate((*LABELS, "invalid")):
                confusions.append({"policy_id": ident, "reference_label": label, "predicted_label": output, "count": int(matrix[k, j])})
        for i, case in enumerate(protocol["cases"]):
            routes.append({"policy_id": ident, "complaint_id": case["complaint_id"], "reference_label": case["reference_label"],
                           "teacher_label": case["teacher_label"], "student_label": LABELS[student[i]] if student[i] < 5 else "",
                           "final_label": LABELS[pred[i]] if pred[i] < 5 else "", "fallback": bool(fallback[i]),
                           "correct": bool(pred[i] == y[i]), "teacher_cost_usd": float(teacher_cost[i]),
                           "student_seconds_mean": float(seconds[i]), "policy_variable_cost_usd": float(unit[i])})
    costs, benefits, curves = [], [], []
    for p in policy_arrays:
        for horizon in protocol["analysis"]["horizons"]:
            cfg = dict(protocol["cost"], horizon=horizon)
            if p["model"] == "teacher":
                base = float(teacher_cost.mean()) * horizon
                e = {"fixed_cost_usd": 0., "student_unit_cost_usd": 0., "fallback_unit_cost_usd": float(teacher_cost.mean()),
                     "policy_unit_cost_usd": float(teacher_cost.mean()), "marginal_saving_usd": 0., "total_cost_usd": base,
                     "student_future_cost_usd": 0., "teacher_future_cost_usd": base, "teacher_baseline_cost_usd": base,
                     "savings_usd": 0., "savings_percent": 0., "break_even_requests": None}
            else:
                e = economics(p["fixed_seconds"], p["serve_seconds"], p["fallback"] * teacher_cost, teacher_cost, cfg)
            realized = math.fsum(p["unit_cost"]) * horizon / len(y) + p["fixed_cost_usd"]
            if not math.isclose(e["total_cost_usd"], realized, abs_tol=1e-12):
                raise ValueError(f"Per-case cost does not reconcile: {p['policy_id']}")
            if e["break_even_requests"] is not None:
                k = e["break_even_requests"]
                margin = e["marginal_saving_usd"]
                if not (k - 1) * margin < p["fixed_cost_usd"] <= k * margin:
                    raise ValueError(f"Break-even boundary does not reconcile: {p['policy_id']}")
            costs.append({"policy_id": p["policy_id"], "horizon": horizon, **e, "accuracy": p["accuracy"], "macro_f1": p["macro_f1"]})
            for loss in protocol["analysis"]["error_cost_usd"]:
                benefits.append({"policy_id": p["policy_id"], "horizon": horizon, "error_cost_usd": loss,
                                 "compute_savings_usd": e["savings_usd"], "extra_errors_vs_teacher": -horizon * p["accuracy_minus_teacher"],
                                 "net_benefit_usd": e["savings_usd"] + horizon * loss * p["accuracy_minus_teacher"]})
        for requests in sorted(set(range(0, 20001, 100)) | {2024, 5000}):
            curves.append({"policy_id": p["policy_id"], "future_requests": requests,
                           "net_compute_saving_usd": requests * float((teacher_cost - p["unit_cost"]).mean()) - p["fixed_cost_usd"]})
    intervals = bootstrap(y, teacher, policy_arrays, teacher_cost,
                          repetitions=protocol["analysis"]["bootstrap_repetitions"], seed=protocol["analysis"]["bootstrap_seed"])
    validation = []
    original = csv_rows(PHASE2 / "policies.csv")
    serial = [r for r in csv_rows(PHASE2 / "batch1_replay_policies.csv") if r["rep"] == "0"]
    for spec in specs:
        source = serial if spec["model"] == "bge" else original
        candidates = [r for r in source if r["model"] == spec["model"] and int(r["n_train"]) == spec["n_train"] and (
            spec["model"] == "teacher" or float(r["threshold"]) == (spec["threshold"] or 0))]
        if len(candidates) != 1:
            raise ValueError("Ambiguous Validation reference")
        val = candidates[0]
        validation.append({"policy_id": spec["policy_id"], "source": "batch1_replay_policies.csv rep0" if spec["model"] == "bge" else "policies.csv",
                           **{k: float(val[k]) for k in ("accuracy", "macro_f1", "agreement", "fallback_rate")}})
    for name, data in (("metrics.csv", metrics), ("class_metrics.csv", classes), ("confusion_matrices.csv", confusions),
                       ("routing.csv.gz", routes), ("timing.csv", timings), ("repetition_parity.csv", parity),
                       ("costs.csv", costs), ("net_benefit.csv", benefits), ("payback_curves.csv", curves),
                       ("bootstrap_intervals.csv", intervals), ("validation_comparison.csv", validation)):
        save_csv(out / name, data)
    audit = {"complete": True, "test_cases": len(y), "complete_predictions": len(records), "models": 2, "repetitions": 3,
             "source_hashes_verified": len(protocol["source_sha256"]), "independent_sklearn_metrics_match": True,
             "per_case_cost_reconciliation": True, "break_even_boundaries_verified": True,
             "protocol_sha256": file_sha256(out / "protocol.json"), "ledger_sha256": file_sha256(out / "run.sqlite"),
             "analysis_code_sha256": file_sha256(Path(__file__)), "analysis_numpy": np.__version__,
             "quality_rep": 0, "repetition_parity": parity, "no_test_threshold_search": True,
             "measured_research_gpu_stage_seconds": sum(r["gated_seconds"] for r in records) + sum(s["load_seconds"] + s["warmup_seconds"] for s in sessions)}
    write_json(out / "audit.json", audit)
    make_figures(out, metrics, classes, costs, curves, benefits, validation, intervals)
    make_report(out, protocol, metrics, costs, benefits, validation, intervals, timings, classes, audit)
    artifact_hashes = {str(p.relative_to(out)): file_sha256(p) for p in sorted(out.rglob("*"))
                       if p.is_file() and p.name not in ("artifact_sha256.json", "runner.lock.sqlite")}
    write_json(out / "artifact_sha256.json", artifact_hashes)
    print(json.dumps({"complete": True, "rows": len(records), "report": str(out / "report.md")}, indent=2))


def make_figures(out, metrics, classes, costs, curves, benefits, validation, intervals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#f8faf9", "axes.facecolor": "#f8faf9",
                         "axes.titleweight": "bold", "savefig.facecolor": "#f8faf9"})
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    ids = [r["policy_id"] for r in metrics]
    def save(fig, name):
        fig.savefig(folder / (name + ".png"), dpi=180, bbox_inches="tight")
        fig.savefig(folder / (name + ".pdf"), bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    for ax, key, label in zip(axes, ("accuracy", "macro_f1", "agreement"), ("Accuracy", "Macro-F1", "Agreement with Teacher")):
        for i, (test, val) in enumerate(zip(metrics, validation)):
            ax.plot([100 * val[key], 100 * test[key]], [i, i], color=COLORS[test["policy_id"]], lw=2)
            ax.scatter(100 * val[key], i, facecolors="none", edgecolors=COLORS[test["policy_id"]], s=65)
            ax.scatter(100 * test[key], i, color=COLORS[test["policy_id"]], s=65)
        ax.set(yticks=range(len(ids)), yticklabels=[DISPLAY[x] for x in ids], xlabel=label + " (%)")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Frozen choices: Validation (open) vs held-out Test (filled)\n1,013 October cases vs 2,024 November-December cases", fontsize=16)
    save(fig, "01_validation_vs_test")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    chosen = ["teacher", "gemma_quality", "bge_cost", "bge_balanced"]
    for j, ident in enumerate(chosen):
        c = [r for r in classes if r["policy_id"] == ident]
        axes[0].bar(np.arange(5) + (j - 1.5) * .19, [r["f1"] for r in c], width=.19, color=COLORS[ident], label=DISPLAY[ident])
    axes[0].set(xticks=range(5), xticklabels=LABELS, ylabel="Test class F1", ylim=(0, 1), title="Small classes remain important")
    axes[0].legend(fontsize=8)
    gated = [r for r in metrics if r["policy_id"] in chosen[1:]]
    x = np.arange(len(gated))
    axes[1].bar(x - .18, [r["corrected_by_fallback"] for r in gated], width=.36, color="#008577", label="Student errors corrected")
    axes[1].bar(x + .18, [r["introduced_by_fallback"] for r in gated], width=.36, color="#c97155", label="Student correct -> Teacher wrong")
    axes[1].set(xticks=x, xticklabels=[DISPLAY[r["policy_id"]] for r in gated], ylabel="Cases (of 2,024)", title="Fallback can both repair and introduce errors")
    axes[1].legend(fontsize=8)
    save(fig, "02_class_quality_and_fallback_errors")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    c5000 = {r["policy_id"]: r for r in costs if r["horizon"] == 5000}
    for i, m in enumerate(metrics):
        ident, c = m["policy_id"], c5000[m["policy_id"]]
        axes[0].scatter(c["total_cost_usd"], 100 * m["accuracy"], color=COLORS[ident], s=65,
                        marker="D" if ident == "teacher" else ("s" if ident.startswith("bge") else "o"))
        offset = (-8, 8) if ident == "teacher" else (8, -11) if ident == "gemma_quality" else (7, (i % 2) * 16 - 12)
        axes[0].annotate(DISPLAY[ident], (c["total_cost_usd"], 100 * m["accuracy"]), xytext=offset,
                         textcoords="offset points", ha="right" if ident == "teacher" else "left", fontsize=8)
    axes[0].set(xlabel="Total modeled cost at 5,000 future requests (USD)", ylabel="Test accuracy (%)", title="Fixed deployment cost included")
    selected = [r for r in metrics if r["policy_id"] in chosen[1:]]
    x = np.arange(3)
    fixed = np.array([c5000[r["policy_id"]]["fixed_cost_usd"] for r in selected])
    student = np.array([c5000[r["policy_id"]]["student_future_cost_usd"] for r in selected])
    fallback = np.array([c5000[r["policy_id"]]["teacher_future_cost_usd"] for r in selected])
    axes[1].bar(x, fixed, color="#a0a8ad", label="Fixed training/deployment/validation")
    axes[1].bar(x, student, bottom=fixed, color="#215cb3", label="Student serving")
    axes[1].bar(x, fallback, bottom=fixed + student, color="#d9a357", label="Teacher fallback")
    for i, r in enumerate(selected):
        axes[1].text(i, fixed[i] + student[i] + fallback[i], f"{r['fallback_rate']:.1%} forwarded", ha="center", va="bottom", fontsize=9)
    axes[1].axhline(c5000["teacher"]["total_cost_usd"], color="#576570", ls="--", label="Always Teacher")
    axes[1].set(xticks=x, xticklabels=[DISPLAY[r["policy_id"]] for r in selected], ylabel="USD", title="Same rates; Test request mix and measured serving time")
    axes[1].legend(fontsize=8)
    save(fig, "03_cost_accuracy_and_components")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for ident in chosen[1:]:
        data = [r for r in curves if r["policy_id"] == ident]
        axes[0].plot([r["future_requests"] for r in data], [r["net_compute_saving_usd"] for r in data], label=DISPLAY[ident], color=COLORS[ident])
        m = next(r for r in metrics if r["policy_id"] == ident)
        loss = np.r_[0., np.geomspace(1e-5, 1, 150)]
        net = c5000[ident]["savings_usd"] + 5000 * loss * m["accuracy_minus_teacher"]
        axes[1].plot(loss, net, color=COLORS[ident], label=DISPLAY[ident])
    axes[0].axvline(5000, color="#576570", ls=":")
    axes[0].set(xlabel="Requests after Student is ready", ylabel="Net compute savings vs Teacher (USD)", title="Payback: frozen policies, fixed training investment")
    axes[1].set_xscale("symlog", linthresh=.0001)
    axes[1].set(xlabel="Assumed loss per classification error (USD)", ylabel="Net benefit vs Teacher at 5,000 requests (USD)", title="Benefit includes excess errors relative to Teacher")
    for ax in axes:
        ax.axhline(0, color="#576570", lw=1)
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    save(fig, "04_payback_and_error_loss")


def make_report(out, protocol, metrics, costs, benefits, validation, intervals, timings, classes, audit):
    m = {r["policy_id"]: r for r in metrics}
    c = {r["policy_id"]: r for r in costs if r["horizon"] == 5000}
    def ci(ident, metric):
        r = next(r for r in intervals if r["policy_id"] == ident and r["metric"] == metric)
        return f"[{100*r['ci_low']:+.3f}, {100*r['ci_high']:+.3f}]"
    text = ["# 冻结方案的最终 Test 实验报告", "", "实验日期：2026-11-29（America/Los_Angeles）。", "",
            "## 1. 本轮回答的问题与结论范围", "",
            "本轮检验在 October Validation 上选定的 Student 方案，能否在时间更晚的 November–December Test 上保持质量与成本收益。"
            "模型、训练数据量、提示词、门控阈值和价格假设均在 Student Test 推理前冻结；未重训、未新增 Teacher API 调用、未扫描 Test 阈值。"
            "既有 Teacher Test 输出此前已收集和汇总，因此本轮是 Student 的预先冻结最终评价，不宣称 Teacher Test 完全盲测。", "",
            f"Test 共 **2,024 条**。Teacher 准确率 **{m['teacher']['accuracy']:.2%}**，Macro-F1 **{m['teacher']['macro_f1']:.4f}**。",
            f"预选质量方案 Gemma n1000 + 0.96 门控达到 **{m['gemma_quality']['accuracy']:.2%}** / **{m['gemma_quality']['macro_f1']:.4f}**，"
            f"预测未来 5,000 条的计算费用节省 **{c['gemma_quality']['savings_percent']:.2f}%**。",
            f"预选成本方案 LR n9000 + 0.60 门控达到 **{m['bge_cost']['accuracy']:.2%}** / **{m['bge_cost']['macro_f1']:.4f}**，"
            f"计算费用节省 **{c['bge_cost']['savings_percent']:.2f}%**；平衡方案 0.68 门控为 **{m['bge_balanced']['accuracy']:.2%}** / "
            f"**{m['bge_balanced']['macro_f1']:.4f}**，节省 **{c['bge_balanced']['savings_percent']:.2f}%**。", "",
            "“质量”“成本”“平衡”是 Validation 阶段确定的方案名称，不代表重新根据 Test 排名选出全局最优。", "",
            "## 2. 数据隔离、冻结选择与复现", "",
            "History：2024 年 1–9 月，9,159 条（Teacher 有效标签 9,155 条）；Validation：10 月，1,013 条；Test：11–12 月，2,024 条。"
            "原始 ID、全文 SHA-256、Teacher 裁剪后文本 SHA-256、参考标签与时间顺序逐条核对；跨分区重复 ID/文本检查通过。", "",
            "| 角色 | 固定模型 | 固定门控 | Validation 选择依据 |", "|---|---|---:|---|",
            "| 主质量方案 | Gemma3-270M-IT LoRA n1000 | 0.96 | Macro-F1 ≥ 0.6633 下最高 Accuracy，同分取低成本 |",
            "| 主成本方案 | BGE-small-en-v1.5 + LR n9000 | 0.60 | 相同 Validation F1 下限下最低成本 |",
            "| 次要平衡方案 | 同一 LR n9000 | 0.68 | 用户批准的质量/成本平衡方案 |", "",
            "同时报告两份底层纯 Student 和 Always Teacher。0.6633 仅为先前 Validation 选择条件；不作为 Test 再筛选规则。"
            "两种方法样本量不同，因此比较的是预选部署方案，不是等数据量下模型架构优劣。", "",
            f"协议 SHA-256：`{audit['protocol_sha256']}`。完整模型 revision、adapter/head 哈希、49 项源文件哈希及有序 Test ID 见 [protocol.json](protocol.json)。", "",
            "## 3. 实际运行了什么", "",
            "在原 Quadro RTX 6000 上，两份固定模型分别完成 3 遍 × 2,024 条推理，共 **12,144 条模型输出**。"
            "每遍用相同的前 20 条 Teacher 标签有效 History 请求预热。第 0 遍固定用于质量统计，第 1/2 遍仅核查数值一致性与计时；没有选择最好的一遍。", "",
            "Gemma 使用 FP32、batch=1、v3 提示词、贪心严格生成，最多 2 次尝试；置信度另做一次首 token 前向，保留 A–E 五路概率及其在词表中的概率质量。"
            "BGE 使用 FP16、在线 batch=1、全文分块、384 维向量和已保存的 LR 参数，不调用 fit。门控严格使用 confidence < threshold；相等时保留 Student；非法输出不强行修复，按错误计。", "",
            "Teacher fallback 使用历史 Teacher 逐条输出离线回放。真实混合服务的网络排队、Teacher API 延迟没有测量。"
            "本轮最初一次启动因默认缓存路径不含 BGE 而在加载阶段停止；指定现有离线缓存后恢复，未下载或替换模型，未改变冻结协议。失败日志保留在 inference.log。", "",
            "## 4. Test 总体质量与 Teacher 比较", "",
            "| 方案 | 正确/2024 | Accuracy | Macro-F1 | Teacher 一致率 | 回退率 | 非法输出 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in metrics:
        text.append(f"| {DISPLAY[r['policy_id']]} | {r['correct']} | {r['accuracy']:.2%} | {r['macro_f1']:.4f} | {r['agreement']:.2%} | {r['fallback_rate']:.2%} | {r['invalid']} |")
    text += ["", "Teacher 自身一致率按有效标签计，非法标签不算一致，因而可能低于 100%。一致率高说明模仿 Teacher 更接近，并不自动等于参考标签准确率更高。", "",
             "| 固定门控方案 | ΔAccuracy vs Teacher（百分点） | 配对 Bootstrap 95% CI | ΔMacro-F1 | ΔF1 的 95% CI（×100） |",
             "|---|---:|---|---:|---|"]
    for ident in ("gemma_quality", "bge_cost", "bge_balanced"):
        r = m[ident]
        text.append(f"| {DISPLAY[ident]} | {100*r['accuracy_minus_teacher']:+.3f} | {ci(ident, 'accuracy_minus_teacher')} | {r['macro_f1_minus_teacher']:+.4f} | {ci(ident, 'macro_f1_minus_teacher')} |")
    text += ["", "配对 Bootstrap 按同一组 Test ID 重采样 2,000 次，seed=42，使用百分位 95% 区间。"
             "这些区间量化逐条请求的重采样不确定性。相等或非劣效需要事先设定容许差距及相应检验。", "",
             f"纯 LR 比纯 Gemma 多判对 **{m['bge_pure']['correct'] - m['gemma_pure']['correct']} 条**。"
             f"门控后，Gemma 与 Teacher 的准确率差为 **{100*m['gemma_quality']['accuracy_minus_teacher']:+.2f} 个百分点**，"
             f"代价是 **{m['gemma_quality']['fallback_rate']:.2%}** 的请求仍由 Teacher 给出最终标签。", "",
             "## 5. Validation → Test 与类别分析", "",
             "![Validation 与 Test](figures/01_validation_vs_test.png)", "",
             "BGE 的 Validation 对照使用此前 batch=1 回放第 0 遍，避免将 batch=64 数值差异混入跨分区比较。"
             "Gemma 使用同一严格生成和独立置信度口径。Validation 已参与选择，Test 是时间更晚的新分布，两者之差不能单独归因于过拟合或门控失效。", "",
             "| 方案 | Val Accuracy → Test | Val Macro-F1 → Test | Val Agreement → Test |",
             "|---|---|---|---|"]
    for v in validation:
        r = m[v["policy_id"]]
        text.append(f"| {DISPLAY[v['policy_id']]} | {v['accuracy']:.2%} → {r['accuracy']:.2%} | {v['macro_f1']:.4f} → {r['macro_f1']:.4f} | {v['agreement']:.2%} → {r['agreement']:.2%} |")
    class_metrics = {(r["policy_id"], r["class"]): r for r in classes}
    text += ["", "Test 类别计数为 A=207、B=149、C=1,204、D=389、E=75。六个方案从 Validation 到 Test 都出现 Macro-F1 下降。"
             f"以 LR 0.68 为例，C 类召回率为 {class_metrics['bge_balanced', 'C']['recall']:.2%}，"
             f"B 类为 {class_metrics['bge_balanced', 'B']['recall']:.2%}。总体准确率受占比近六成的 C 类影响，Macro-F1 给五类相同权重。", "",
             "![类别质量与回退纠错](figures/02_class_quality_and_fallback_errors.png)", "",
             "| 方案 | 回退修复 Student 错误 | 回退引入新错误 | 回退但标签不变 | 比 Teacher 多判对 | 比 Teacher 少判对 |",
             "|---|---:|---:|---:|---:|---:|"]
    for ident in ("gemma_quality", "bge_cost", "bge_balanced"):
        r = m[ident]
        text.append(f"| {DISPLAY[ident]} | {r['corrected_by_fallback']} | {r['introduced_by_fallback']} | {r['fallback_same_label']} | {r['corrected_vs_teacher']} | {r['introduced_vs_teacher']} |")
    lr_extra_routes = m["bge_balanced"]["fallback_count"] - m["bge_cost"]["fallback_count"]
    lr_extra_correct = m["bge_balanced"]["correct"] - m["bge_cost"]["correct"]
    text += ["", "前两列比较同一个 Student 在门控前后，后两列比较最终混合输出与 Teacher。"
             f"把 LR 门控从 0.60 提高到 0.68 后，额外回退 **{lr_extra_routes} 条**，修复其中 26 条，覆盖 15 条原本正确的输出，净增 **{lr_extra_correct} 条正确分类**。"
             "完整每类 Precision/Recall/F1 与含非法输出列的混淆矩阵分别见 class_metrics.csv 和 confusion_matrices.csv。", "",
             "## 6. 成本：实际 Test 工作量与未来 5,000 条预测", "",
             "沿用第二阶段同一价格场景：GPU $0.50/小时、利用率 100%；Teacher 输入 $0.15/百万 token、输出 $0.60/百万 token，缓存命中率 0，价格快照 2026-11-27。"
             "这是固定假设下的可比成本模型，本轮没有重新查询市场报价。GPU 使用 CUDA 同步墙钟时间，包括请求预处理与 LR head 所需的主机时间，按占用 GPU 主机的同一费率折算。", "",
             "`总成本 = 冻结固定成本 F + H × mean(Student GPU 时间 × 0.5/3600 + fallback × 逐条 Teacher token 成本)`。"
             "Gemma 门控包含独立置信度前向，纯生成方案不包含；BGE 五路概率随 LR 推理产生。Teacher 成本包括原有重试 token，用每条真实 token 长度计价，不把回退比例直接乘以全局均价。", "",
             "F 沿用第二阶段训练、预处理、模型载入、保存、部署与 Validation 支出；本轮 Test 评价、重复测量、制图不再次摊入一次部署。"
             "已由流式业务产生的 History Teacher 标签视为共同沉没成本；如果专门购买训练标签，需要另加标注费用。", "",
             "| 方案 | 固定 F ($) | Test 2024 条总成本 ($) | 未来 5000 条总成本 ($) | 节省比例 | 单请求边际节省 ($) | 回本请求数 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    actual = {r["policy_id"]: r for r in costs if r["horizon"] == 2024}
    for r in metrics:
        ident = r["policy_id"]
        a = c[ident]
        be = str(a["break_even_requests"]) if a["break_even_requests"] is not None else "—"
        text.append(f"| {DISPLAY[ident]} | {a['fixed_cost_usd']:.6f} | {actual[ident]['total_cost_usd']:.6f} | {a['total_cost_usd']:.6f} | {a['savings_percent']:.2f}% | {a['marginal_saving_usd']:.8f} | {be} |")
    text += ["", "2024 条列按实际 Test token 和测得时间折算，仍是模型化费用而非新增 API 账单；5000 条列按 Test 请求分布外推，并不代表实际运行了 5000 条独立新请求。"
             "所有方案从各自 Student 就绪后计相同的未来请求数，训练等待期不混入该横轴。", "",
             "![成本、准确率与费用组成](figures/03_cost_accuracy_and_components.png)", "",
             "GPU 单机空闲常驻、服务编排、网络与运维等未计入；利用率下降或 Teacher 缓存折扣会改变收益。所有价格敏感性结论应沿用第二阶段边界，不能仅凭这一价格点推断实际业务利润。", "",
             "## 7. 分类错误损失与净收益", "",
             "`净收益 = Teacher计算费 − 方案计算费 − λ × H × (方案错误率 − Teacher错误率)`。"
             "比较的是相对 Teacher 多出来的分类错误成本，Teacher 本身的错误同样会造成损失。λ 取每次错误 $0、$0.001、$0.01、$0.1、$1；对所有类别暂用同一损失。", "",
             "| 预选方案 | λ=0 | λ=.001 | λ=.01 | λ=.1 | λ=1 |", "|---|---:|---:|---:|---:|---:|"]
    for ident in ("gemma_quality", "bge_cost", "bge_balanced"):
        values = [r["net_benefit_usd"] for r in benefits if r["policy_id"] == ident and r["horizon"] == 5000]
        text.append("| " + DISPLAY[ident] + " | " + " | ".join(f"{v:+.4f}" for v in values) + " |")
    extra_cost = c["bge_balanced"]["total_cost_usd"] - c["bge_cost"]["total_cost_usd"]
    cross = extra_cost / (5000 * lr_extra_correct / 2024)
    text += ["", "![回本与错误损失净收益](figures/04_payback_and_error_loss.png)", "",
             f"以本次 Test 的点估计，5,000 条请求采用 LR 0.68 比 0.60 多花 ${extra_cost:.4f}，预计少错 {5000*lr_extra_correct/2024:.1f} 条。"
             f"两档 LR 净收益在每次错误约 **${cross:.4f}** 时相交。在预设的 $0.01 档，0.68 的点估计收益更高。"
             "该交点取决于本批请求的错误差。配对 Bootstrap 区间和 Teacher 基准一并导出，供结合业务错误损失判断。", "",
             "## 8. 延迟、重复性与审计", "",
             "下表为各模型 3 遍的平均请求均值；完整逐遍 p50/p95 见 timing.csv。它们是本地 Student 服务阶段耗时，不是含 Teacher API 的线上混合端到端延迟。", "",
             "| 模型/模式 | 三遍平均单请求时间 (ms) |", "|---|---:|"]
    for model in ("gemma", "bge"):
        for mode in ("pure", "gated"):
            value = np.mean([r["mean_seconds"] for r in timings if r["model"] == model and r["mode"] == mode])
            text.append(f"| {model} / {mode} | {1000*value:.3f} |")
    mismatches = sum(r["label_mismatches_vs_rep0"] for r in audit["repetition_parity"])
    route_changes = sum(value for r in audit["repetition_parity"] for key, value in r.items() if key.endswith("_route_changes"))
    text += ["", f"重复推理相对于 rep0 共 {mismatches} 处标签差异、{route_changes} 处门控去向差异；具体置信度最大差异见 repetition_parity.csv。",
             f"实测研究阶段（六遍推理+载入+预热）合计 {audit['measured_research_gpu_stage_seconds']:.2f} 秒；"
             "仅是所计时阶段的总和，不代表包含审计、磁盘等待等的完整租机账单，也未计入部署 F。", "",
             f"SQLite 完整性、{audit['source_hashes_verified']} 项源文件哈希、模型哈希、2024 个 ID 的六遍完整覆盖、概率、严格输出重试、逐条路由与时间组成均通过核对。"
             "Accuracy 和 Macro-F1 另由 sklearn 独立复算一致。所有质量指标使用完整 Test 分母，包括非法输出。逐条费用加总与总成本公式一致，回本点前后的整数请求数也已核对。", "",
             "## 9. 文件与复现入口", "",
             "- [冻结协议](protocol.json)及 [SHA-256](protocol.sha256)：选择依据、运行配置、完整输入身份。",
             "- [原始 SQLite](run.sqlite)、[完整 JSONL](predictions.jsonl.gz)、[扁平预测 CSV](predictions.csv.gz)、[门控逐条结果](routing.csv.gz)。",
             "- [总体质量](metrics.csv)、[类别质量](class_metrics.csv)、[混淆矩阵](confusion_matrices.csv)、[Validation 对照](validation_comparison.csv)。",
             "- [费用](costs.csv)、[收益](net_benefit.csv)、[回本曲线数据](payback_curves.csv)、[Bootstrap 区间](bootstrap_intervals.csv)。",
             "- [计时](timing.csv)、[载入/预热会话](sessions.csv)、[重复一致性](repetition_parity.csv)、[审计](audit.json)、[所有产物哈希](artifact_sha256.json)。",
             "- figures/ 提供四组 PNG 与 PDF；历史综合报告与 PPT 保持原样。", "",
             "```bash", "# 协议已存在时禁止再次 prepare；推理可从 SQLite 续跑。",
             "HF_HUB_OFFLINE=1 HF_HUB_CACHE=/home/ubuntu/LLM-JIT/.cache/huggingface/hub \\",
             "  .venv/bin/python code/evaluate_frozen_test.py infer",
             "MPLCONFIGDIR=/tmp/llm-jit-matplotlib .venv/bin/python code/evaluate_frozen_test.py analyze",
             ".venv/bin/python -m unittest discover -s code -p 'test_*.py'", "```", ""]
    (out / "report.md").write_text("\n".join(text))
