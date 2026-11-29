"""Reproduce retrospective 5,000-request economics from frozen experiment evidence."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BGE = ROOT / "result/validation/bge-small-en-v1.5-v3-embedding-lr"
TEACHER = ROOT / "output/baseline_v3/teacher_deepseek-v4.1-flash-1017_all"
SIZES = (0, 100, 200, 500, *range(1000, 9001, 1000))
LABELS = ("A", "B", "C", "D", "E")
THRESHOLDS = sorted(set([round(i / 100, 2) for i in range(101)] + [.995]))
SOURCES = {}


def track(path):
    path = Path(path)
    SOURCES[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def js(path):
    return json.loads(track(path).read_text())


def rows(path):
    with track(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def save_csv(path, values):
    if not values:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in values for k in r))
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def encode(values):
    mapping = {c: i for i, c in enumerate((*LABELS, ""))}
    return np.array([mapping[v] for v in values], dtype=np.int8)


def quality(y, p, teacher):
    f1 = []
    for k in range(5):
        denominator = int((y == k).sum() + (p == k).sum())
        f1.append(2 * int(((y == k) & (p == k)).sum()) / denominator if denominator else 0.)
    return {"accuracy": float((y == p).mean()), "macro_f1": float(np.mean(f1)),
            "agreement": float(((p == teacher) & (teacher < 5)).mean()),
            "error_rate": float((y != p).mean()), "valid_rate": float((p < 5).mean())}


def unit_teacher(input_tokens, output_tokens, cfg):
    rate = cfg["teacher_input_per_million"] * (1 - cfg["cache_fraction"]) + cfg["teacher_cached_per_million"] * cfg["cache_fraction"]
    return (np.asarray(input_tokens) * rate + np.asarray(output_tokens) * cfg["teacher_output_per_million"]) / 1e6


def economics(fixed_seconds, serve_seconds, fallback_cost, teacher_cost, cfg):
    fixed = fixed_seconds * cfg["gpu_hourly_usd"] / 3600
    gpu_unit = float(np.mean(serve_seconds)) * cfg["gpu_hourly_usd"] / (3600 * cfg["utilization"])
    fallback_unit = float(np.mean(fallback_cost))
    teacher_unit = float(np.mean(teacher_cost))
    marginal = teacher_unit - gpu_unit - fallback_unit
    total = fixed + cfg["horizon"] * (gpu_unit + fallback_unit)
    base = cfg["horizon"] * teacher_unit
    max_hourly = 3600 * cfg["horizon"] * (teacher_unit - fallback_unit) / (
        fixed_seconds + cfg["horizon"] * float(np.mean(serve_seconds)) / cfg["utilization"])
    return {"fixed_cost_usd": fixed, "student_unit_cost_usd": gpu_unit,
            "fallback_unit_cost_usd": fallback_unit, "policy_unit_cost_usd": gpu_unit + fallback_unit,
            "marginal_saving_usd": marginal, "total_cost_usd": total,
            "student_future_cost_usd": cfg["horizon"] * gpu_unit,
            "teacher_future_cost_usd": cfg["horizon"] * fallback_unit,
            "teacher_baseline_cost_usd": base, "savings_usd": base - total,
            "savings_percent": 100 * (base - total) / base,
            "break_even_requests": math.ceil(fixed / marginal) if marginal > 0 else None,
            "max_profitable_gpu_hourly_usd": max_hourly}


def upper_envelope(policies, horizon, teacher_accuracy, min_f1=None):
    """Exact upper hull of a + b*lambda, restricted to lambda >= 0."""
    lines = {}
    for p in policies:
        if min_f1 is not None and p["macro_f1"] < min_f1:
            continue
        slope = round(horizon * (p["accuracy"] - teacher_accuracy), 10)
        if slope not in lines or p["savings_usd"] > lines[slope][0]:
            lines[slope] = (p["savings_usd"], p["policy_id"])
    hull = []
    for slope in sorted(lines):
        intercept, ident = lines[slope]
        start = -math.inf
        while hull:
            old = hull[-1]
            start = (old[1] - intercept) / (slope - old[0])
            if start > old[3]:
                break
            hull.pop()
        hull.append((slope, intercept, ident, start if hull else -math.inf))
    result = []
    for i, (slope, intercept, ident, start) in enumerate(hull):
        end = hull[i + 1][3] if i + 1 < len(hull) else math.inf
        if end <= 0:
            continue
        result.append({"policy_id": ident, "lambda_from_usd": max(0, start),
                       "lambda_to_usd": None if math.isinf(end) else end,
                       "benefit_intercept_usd": intercept, "avoided_errors": slope})
    return result


def align(data, ids):
    index = {r["complaint_id"]: r for r in data}
    assert len(index) == len(data) == len(ids) and set(index) == set(ids), "Missing or duplicate paired IDs"
    return [index[cid] for cid in ids]


def load_evidence(benchmark):
    summary = js(benchmark / "summary.json")
    assert summary["gpu"] == "Quadro RTX 6000"
    assert summary["repetitions"] == 3
    assert summary["benchmark_sha256"] == hashlib.sha256((ROOT / "code/benchmark_costs.py").read_bytes()).hexdigest()
    raw_t = rows(TEACHER / "predictions.csv")
    val_t = [r for r in raw_t if r["split"] == "validation"]
    ids = [r["complaint_id"] for r in val_t]
    assert len(ids) == len(set(ids)) == 1013
    db = sqlite3.connect(track(TEACHER / "run.sqlite").as_uri() + "?mode=ro", uri=True)
    usage = {cid: (inp, out, attempts) for cid, inp, out, attempts in db.execute(
        "SELECT complaint_id, SUM(COALESCE(prompt_tokens,0)), SUM(COALESCE(completion_tokens,0)), COUNT(*) FROM attempts GROUP BY complaint_id")}
    db.close()
    y, teacher = encode([r["reference_label"] for r in val_t]), encode([r["teacher_label"] for r in val_t])
    inputs = np.array([usage[cid][0] for cid in ids])
    outputs = np.array([usage[cid][1] for cid in ids])
    benchmark_rows = rows(benchmark / "per_case.csv")
    timed = defaultdict(list)
    for r in benchmark_rows:
        timed[r["model"], int(r["n_train"]), r["complaint_id"]].append(float(r["seconds"]))
    manifest = js(ROOT / "data/lora/teacher_deepseek-v4.1-flash-1017_v3/manifest.json")
    assert SOURCES[str((TEACHER / "predictions.csv").relative_to(ROOT))] == manifest["source"]["teacher_predictions_csv_sha256"]
    assert SOURCES[str((TEACHER / "run.sqlite").relative_to(ROOT))] == manifest["source"]["teacher_ledger_sha256"]
    milestones = {p["n_rows"]: p for p in manifest["prefixes"]}
    bge = defaultdict(list)
    for r in rows(BGE / "predictions.csv"):
        bge[int(r["n_train"])].append(r)
    models, ledger = [], []
    clip = np.array([np.mean(summary["clipping_seconds_per_case"][cid]) for cid in ids])
    cold = {k: float(np.mean(v)) for k, v in summary["cold_loads"].items()}
    for family in ("bge", "gemma"):
        for n in SIZES:
            milestone = milestones[n] if n else {"trigger_sequence_no": 0, "trigger_received_at_utc": ""}
            if family == "bge":
                data = align(bge[n], ids)
                head = js(BGE / f"models/n{n:04d}.json")
                pred = encode([r["five_way_label"] for r in data])
                confidence = np.array([float(r["confidence"]) for r in data])
                base_seconds = np.array([np.mean(timed[family, n, cid]) for cid in ids])
                gate_seconds = np.zeros(len(ids))
                train_seconds = float(head["fit_seconds"])
                prep_seconds = summary["input_audit_seconds"] + float(np.mean(summary["bge_prefix"][str(n)]))
                train_load = cold["bge"]
                deploy_load = cold["bge"]
                save_seconds = summary["bge_head_save_seconds"][str(n)]
                validation_seconds = float(np.mean(summary["bge_validation_batch64_seconds"])) + sum(
                    float(r["head_seconds"]) for r in benchmark_rows if r["model"] == "bge" and int(r["n_train"]) == n
                ) / summary["repetitions"]
                gate_validation = 0.
            else:
                path = ROOT / (f"output/lora_eval/gemma3-270m-it_v3_n{n:04d}_validation" if n else
                               "output/baseline_v3/student_gemma3-270m-it_validation_cuda_run3")
                data = align(rows(path / "predictions.csv"), ids)
                assert js(path / "metrics.json")["complete"]
                pred = encode([r["student_label"] for r in data])
                base_seconds = np.array([float(r["seconds"]) for r in data]) + clip
                if n:
                    confidence_data = align(rows(ROOT / f"output/confidence/gemma3-270m-it-v3-lora-curve/n{n:04d}/gemma3-270m-it_v3_n{n:04d}_validation.csv"), ids)
                    assert all(r["strict_label"] == d["student_label"] for r, d in zip(confidence_data, data))
                    confidence = np.array([float(r["confidence"]) for r in confidence_data])
                    gate_seconds = np.array([np.mean(timed[family, n, cid]) for cid in ids])
                    train = js(ROOT / f"output/lora/gemma3-270m-it_v3_n{n:04d}/training.json")
                    assert train["gpu"] == "Quadro RTX 6000"
                    train_seconds = train["training_seconds"]
                    prep_seconds = summary["gemma"][str(n)]["preparation_seconds"]
                    save_seconds = summary["gemma"][str(n)]["save_seconds"]
                    train_load = cold["gemma_train"]
                    deploy_load = cold["gemma_adapter"] + summary["clip_tokenizer_load_seconds"]
                    gate_validation = float(gate_seconds.sum())
                else:
                    confidence = None
                    gate_seconds = np.zeros(len(ids))
                    train_seconds = prep_seconds = save_seconds = train_load = gate_validation = 0.
                    deploy_load = cold["gemma_base"] + summary["clip_tokenizer_load_seconds"]
                validation_seconds = float(base_seconds.sum())
            assert np.array_equal(encode([r["reference_label"] for r in data]), y)
            assert np.array_equal(encode([r["teacher_label"] for r in data]), teacher)
            if confidence is not None:
                assert np.isfinite(confidence).all() and ((confidence >= 0) & (confidence <= 1)).all()
            model = {"model": family, "n_train": n, "trigger_sequence_no": milestone["trigger_sequence_no"],
                     "trigger_received_at_utc": milestone["trigger_received_at_utc"],
                     "training_seconds": train_seconds, "preparation_seconds": prep_seconds,
                     "train_load_seconds": train_load, "deployment_load_seconds": deploy_load,
                     "save_seconds": save_seconds, "validation_seconds": validation_seconds,
                     "gate_validation_seconds": gate_validation,
                     "fixed_seconds": train_seconds + prep_seconds + train_load + deploy_load + save_seconds + validation_seconds,
                     "inference_seconds_mean": float(base_seconds.mean()),
                     "confidence_seconds_mean": float(gate_seconds.mean()),
                     "history_input_tokens": sum(usage[r["complaint_id"]][0] for r in raw_t if r["split"] == "history" and int(r["sequence_no"]) <= milestone["trigger_sequence_no"]),
                     "history_output_tokens": sum(usage[r["complaint_id"]][1] for r in raw_t if r["split"] == "history" and int(r["sequence_no"]) <= milestone["trigger_sequence_no"]),
                     "prediction": pred, "confidence": confidence, "base_seconds": base_seconds, "gate_seconds": gate_seconds}
            models.append(model)
            for i, cid in enumerate(ids):
                ledger.append({"model": family, "n_train": n, "complaint_id": cid,
                    "reference_label": LABELS[y[i]], "teacher_label": (*LABELS, "")[teacher[i]],
                    "student_label": (*LABELS, "")[pred[i]], "confidence": float(confidence[i]) if confidence is not None else None,
                    "input_tokens": int(inputs[i]), "output_tokens": int(outputs[i]), "teacher_attempts": usage[cid][2],
                    "student_seconds": float(base_seconds[i]), "gate_seconds": float(gate_seconds[i])})
    return summary, models, ledger, y, teacher, inputs, outputs


def build_policies(models, y, teacher, inputs, outputs, cfg):
    teacher_cost = unit_teacher(inputs, outputs, cfg)
    baseline = cfg["horizon"] * float(teacher_cost.mean())
    policies = [{"policy_id": "teacher", "model": "teacher", "n_train": 0, "threshold": None,
        **quality(y, teacher, teacher), "fallback_rate": 1., "expected_errors": cfg["horizon"] * float((teacher != y).mean()),
        "fixed_seconds": 0., "fixed_cost_usd": 0., "student_future_cost_usd": 0.,
        "teacher_future_cost_usd": baseline, "student_unit_cost_usd": 0.,
        "fallback_unit_cost_usd": float(teacher_cost.mean()), "policy_unit_cost_usd": float(teacher_cost.mean()),
        "marginal_saving_usd": 0., "total_cost_usd": baseline, "teacher_baseline_cost_usd": baseline,
        "savings_usd": 0., "savings_percent": 0., "break_even_requests": None,
        "max_profitable_gpu_hourly_usd": None, "inference_seconds_mean": 0.,
        "fallback_input_tokens_mean": float(inputs.mean()), "fallback_output_tokens_mean": float(outputs.mean()),
        "history_cost_usd": 0., "lifecycle_total_cost_usd": baseline, "lifecycle_savings_percent": 0.}]
    arrays = {"teacher": (teacher, np.zeros(len(y)), teacher_cost)}
    for model in models:
        for threshold in THRESHOLDS if model["confidence"] is not None else [0.]:
            gated = threshold > 0
            mask = model["confidence"] < threshold if gated else np.zeros(len(y), dtype=bool)
            pred = np.where(mask, teacher, model["prediction"])
            serving = model["base_seconds"] + (model["gate_seconds"] if gated else 0)
            fixed = model["fixed_seconds"] + (model["gate_validation_seconds"] if gated else 0)
            ident = f'{model["model"]}_n{model["n_train"]:04d}_t{threshold:.3f}'
            scores = quality(y, pred, teacher)
            history = float(unit_teacher(model["history_input_tokens"], model["history_output_tokens"], cfg))
            costs = economics(fixed, serving, mask * teacher_cost, teacher_cost, cfg)
            policy = {"policy_id": ident, "model": model["model"], "n_train": model["n_train"], "threshold": threshold,
                      **scores, "fallback_rate": float(mask.mean()), "expected_errors": cfg["horizon"] * scores["error_rate"],
                      "fixed_seconds": fixed, **costs, "inference_seconds_mean": float(serving.mean()),
                      "fallback_input_tokens_mean": float((inputs * mask).mean()),
                      "fallback_output_tokens_mean": float((outputs * mask).mean()),
                      "history_cost_usd": history, "lifecycle_total_cost_usd": history + costs["total_cost_usd"],
                      "lifecycle_savings_percent": 100 * costs["savings_usd"] / (history + baseline)}
            policies.append(policy)
            arrays[ident] = (pred, serving, teacher_cost * mask)
    return policies, arrays


def sensitivity(policies, cfg):
    values = []
    lambdas = np.r_[0, np.logspace(-6, 2, 81)]
    teacher = policies[0]
    for gpu in (.05, .1, .25, .5, 1., 2., 4.):
        for utilization in (.1, .25, .5, 1.):
            for cache in (0., .5, .9):
                scenario = {**cfg, "gpu_hourly_usd": gpu, "utilization": utilization, "cache_fraction": cache}
                t_unit = float(unit_teacher(teacher["fallback_input_tokens_mean"], teacher["fallback_output_tokens_mean"], scenario))
                costs = np.array([p["fixed_seconds"] * gpu / 3600 + cfg["horizon"] * (
                    p["inference_seconds_mean"] * gpu / (3600 * utilization) + float(unit_teacher(
                        p["fallback_input_tokens_mean"], p["fallback_output_tokens_mean"], scenario))) for p in policies])
                savings = cfg["horizon"] * t_unit - costs
                slopes = cfg["horizon"] * np.array([p["accuracy"] - teacher["accuracy"] for p in policies])
                for constraint in ("none", "macro_f1"):
                    eligible = np.array([constraint == "none" or p["macro_f1"] >= cfg["min_macro_f1"] for p in policies])
                    for loss in lambdas:
                        net = np.where(eligible, savings + loss * slopes, -np.inf)
                        i = int(net.argmax())
                        values.append({"gpu_hourly_usd": gpu, "utilization": utilization, "cache_fraction": cache,
                            "constraint": constraint, "error_loss_usd": float(loss), "policy_id": policies[i]["policy_id"],
                            "model": policies[i]["model"], "n_train": policies[i]["n_train"], "threshold": policies[i]["threshold"],
                            "net_benefit_usd": float(net[i]), "total_cost_usd": float(costs[i])})
    return values


def paired_bootstrap(policies, arrays, y, cfg, selected):
    """Case-paired intervals conditional on fixed selected policies and measured timing."""
    rng = np.random.default_rng(cfg["seed"])
    weights = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=cfg["bootstrap"]).astype(float)
    t_pred, _, t_cost = arrays["teacher"]
    results = []
    for p in policies:
        if p["policy_id"] not in selected:
            continue
        pred, seconds, fallback = arrays[p["policy_id"]]
        cost = seconds * cfg["gpu_hourly_usd"] / (3600 * cfg["utilization"]) + fallback
        draws = {"accuracy": weights @ (pred == y) / len(y),
                 "accuracy_difference_vs_teacher": weights @ ((pred == y).astype(float) - (t_pred == y)) / len(y),
                 "savings_usd": cfg["horizon"] * (weights @ (t_cost - cost)) / len(y) - p["fixed_cost_usd"]}
        f1 = np.zeros(cfg["bootstrap"])
        for k in range(5):
            tp = weights @ ((pred == k) & (y == k))
            denom = weights @ ((pred == k).astype(float) + (y == k))
            f1 += np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0) / 5
        draws["macro_f1"] = f1
        for loss in (0., .001, .01, .1, 1.):
            draws[f"net_benefit_at_{loss:g}"] = draws["savings_usd"] + loss * cfg["horizon"] * draws["accuracy_difference_vs_teacher"]
        for metric, values in draws.items():
            low, high = np.quantile(values, [.025, .975])
            results.append({"policy_id": p["policy_id"], "metric": metric, "ci_2.5": float(low), "ci_97.5": float(high)})
    return results


def batch_one_replay(benchmark, models, policies, y, teacher, inputs, outputs, cfg, out):
    """Check whether FP16 batch-size effects change choices, using measured answers."""
    measured = defaultdict(dict)
    for r in rows(benchmark / "per_case.csv"):
        if r["model"] == "bge":
            measured[int(r["rep"]), int(r["n_train"])][r["complaint_id"]] = r
    ids = [r["complaint_id"] for r in rows(TEACHER / "predictions.csv") if r["split"] == "validation"]
    all_rows, all_intervals, deltas = [], {}, []
    for rep in range(3):
        replay_models = []
        for m in models:
            if m["model"] == "gemma":
                replay_models.append(m)
                continue
            replay = [measured[rep, m["n_train"]][cid] for cid in ids]
            replay_models.append({**m, "prediction": encode([r["label"] for r in replay]),
                                  "confidence": np.array([float(r["confidence"]) for r in replay])})
        replay_policies, _ = build_policies(replay_models, y, teacher, inputs, outputs, cfg)
        for p, original in zip(replay_policies, policies, strict=True):
            assert p["policy_id"] == original["policy_id"]
            all_rows.append({"rep": rep, **p})
            if p["model"] == "bge":
                old = next(m for m in models if m["model"] == "bge" and m["n_train"] == p["n_train"])
                new = next(m for m in replay_models if m["model"] == "bge" and m["n_train"] == p["n_train"])
                deltas.append({"rep": rep, "policy_id": p["policy_id"],
                               "routing_changes": int(((old["confidence"] < p["threshold"]) != (new["confidence"] < p["threshold"])).sum()),
                               "accuracy_difference": p["accuracy"] - original["accuracy"],
                               "macro_f1_difference": p["macro_f1"] - original["macro_f1"],
                               "cost_difference_usd": p["total_cost_usd"] - original["total_cost_usd"]})
        all_intervals[str(rep)] = {
            "unconstrained": upper_envelope(replay_policies, cfg["horizon"], policies[0]["accuracy"]),
            "macro_f1_constrained": upper_envelope(replay_policies, cfg["horizon"], policies[0]["accuracy"], cfg["min_macro_f1"])}
    save_csv(out / "batch1_replay_policies.csv", all_rows)
    save_csv(out / "batch1_replay_differences.csv", deltas)
    save_json(out / "batch1_replay_optimal_intervals.json", all_intervals)


def hyperparameter_appendix(cfg, out):
    """Separate existing rank/LR sweep; core-only costs are explicit lower bounds."""
    results = []
    for path in sorted((ROOT / "output/lora").glob("gemma3-270m-it_v3_n9000_r*/training.json")):
        train = js(path)
        if train["gpu"] != "Quadro RTX 6000":
            continue
        run = ROOT / "output/lora_eval" / (path.parent.name + "_validation")
        metrics = js(run / "metrics.json")
        predictions = rows(run / "predictions.csv")
        seconds = sum(float(r["seconds"]) for r in predictions) / len(predictions)
        results.append({"run": path.parent.name, "training_seconds": train["training_seconds"],
            "inference_seconds_mean": seconds, "accuracy": metrics["strict_generation"]["accuracy"],
            "macro_f1": metrics["strict_generation"]["macro_f1"],
            "agreement": metrics["strict_generation"]["teacher_agreement_all_cases"],
            "core_cost_lower_bound_usd": cfg["gpu_hourly_usd"] / 3600 * (train["training_seconds"] + cfg["horizon"] * seconds / cfg["utilization"]),
            "scope": "No gate. Excludes preparation, load, save, validation and clipping; not a main-policy candidate."})
    save_csv(out / "hyperparameter_core_cost_appendix.csv", results)


def main(args):
    out = args.output
    cfg = {"horizon": args.horizon, "gpu_hourly_usd": args.gpu_hourly_usd,
           "benchmark_directory": str(args.benchmark.resolve().relative_to(ROOT)) if args.benchmark.resolve().is_relative_to(ROOT) else str(args.benchmark.resolve()),
           "utilization": args.utilization, "cache_fraction": args.cache_fraction,
           "teacher_input_per_million": args.teacher_input_per_million,
           "teacher_cached_per_million": args.teacher_cached_per_million,
           "teacher_output_per_million": args.teacher_output_per_million, "min_macro_f1": .6633,
           "bootstrap": args.bootstrap, "seed": 42,
           "price_source": "https://www.siliconflow.com/pricing", "price_checked_date": "2026-11-27",
           "teacher_model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
           "gpu_price_role": "Illustrative scenario, not a market quote or actual bill",
           "scope": "Same 5000 future requests per ready student; retrospective validation distribution",
           "quality_mode": "Gemma strict generated labels including failures; BGE archived five-way labels",
           "gate_rule": "confidence < threshold; equality retained; no invalid-output override"}
    summary, models, ledger, y, teacher, inputs, outputs = load_evidence(args.benchmark)
    policies, arrays = build_policies(models, y, teacher, inputs, outputs, cfg)
    envelopes = {"unconstrained": upper_envelope(policies, cfg["horizon"], policies[0]["accuracy"]),
                 "macro_f1_constrained": upper_envelope(policies, cfg["horizon"], policies[0]["accuracy"], cfg["min_macro_f1"])}
    selected = {"teacher", *(p["policy_id"] for p in policies if p["threshold"] == 0)}
    selected.update(s["policy_id"] for v in envelopes.values() for s in v)
    for family in ("gemma", "bge"):
        for n in SIZES:
            options = [p for p in policies if p["model"] == family and p["n_train"] == n and p["macro_f1"] >= cfg["min_macro_f1"]]
            if options:
                selected.add(min(options, key=lambda p: p["total_cost_usd"])["policy_id"])
    training = []
    for model in models:
        r = {k: v for k, v in model.items() if not isinstance(v, np.ndarray) and k not in ("confidence", "prediction")}
        r["core_training_cost_usd"] = r["training_seconds"] * cfg["gpu_hourly_usd"] / 3600
        r["fixed_cost_no_gate_usd"] = r["fixed_seconds"] * cfg["gpu_hourly_usd"] / 3600
        r["fixed_cost_gate_usd"] = (r["fixed_seconds"] + r["gate_validation_seconds"]) * cfg["gpu_hourly_usd"] / 3600
        training.append(r)
    save_json(out / "assumptions.json", cfg)
    save_json(out / "optimal_intervals.json", envelopes)
    save_csv(out / "training_costs.csv", training)
    save_csv(out / "policies.csv", policies)
    save_csv(out / "paired_cases.csv.gz", ledger)
    save_csv(out / "selected_policies.csv", [p for p in policies if p["policy_id"] in selected])
    # Concrete routed records for every highlighted strategy, without complaint narratives.
    ids = [r["complaint_id"] for r in ledger if r["model"] == "bge" and r["n_train"] == 0]
    model_lookup = {(m["model"], m["n_train"]): m for m in models}
    routed = []
    for policy in policies:
        if policy["policy_id"] not in selected:
            continue
        pred, seconds, fallback_cost = arrays[policy["policy_id"]]
        if policy["model"] == "teacher":
            mask = np.ones(len(y), dtype=bool)
        else:
            model = model_lookup[policy["model"], policy["n_train"]]
            mask = model["confidence"] < policy["threshold"] if policy["threshold"] else np.zeros(len(y), dtype=bool)
        for i, cid in enumerate(ids):
            routed.append({"policy_id": policy["policy_id"], "complaint_id": cid,
                           "final_label": (*LABELS, "")[pred[i]], "correct": bool(pred[i] == y[i]),
                           "teacher_called": bool(mask[i]), "teacher_cost_usd": float(fallback_cost[i]),
                           "student_cost_usd": float(seconds[i] * cfg["gpu_hourly_usd"] / (3600 * cfg["utilization"]))})
    save_csv(out / "selected_routing.csv.gz", routed)
    save_csv(out / "sensitivity.csv", sensitivity(policies, cfg))
    save_csv(out / "bootstrap_intervals.csv", paired_bootstrap(policies, arrays, y, cfg, selected))
    curves = [{"policy_id": p["policy_id"], "future_requests": k,
               "total_cost_usd": p["fixed_cost_usd"] + k * p["policy_unit_cost_usd"],
               "net_savings_usd": k * p["marginal_saving_usd"] - p["fixed_cost_usd"]}
              for p in policies if p["policy_id"] in selected for k in range(0, cfg["horizon"] + 1, 50)]
    save_csv(out / "payback_curves.csv", curves)
    net = [{"policy_id": p["policy_id"], "error_loss_usd": float(loss),
            "net_benefit_usd": p["savings_usd"] + loss * cfg["horizon"] * (p["accuracy"] - policies[0]["accuracy"])}
           for p in policies if p["policy_id"] in selected for loss in np.r_[0, np.logspace(-6, 2, 161)]]
    save_csv(out / "error_loss_curves.csv", net)
    batch_one_replay(args.benchmark, models, policies, y, teacher, inputs, outputs, cfg, out)
    hyperparameter_appendix(cfg, out)
    for filename in ("cost_analysis.py", "cost_report.py", "benchmark_costs.py"):
        track(ROOT / "code" / filename)
    save_json(out / "source_sha256.json", SOURCES)
    save_json(out / "evidence_summary.json", {"validation_cases": len(y), "input_tokens": int(inputs.sum()),
        "output_tokens": int(outputs.sum()), "policies": len(policies), "teacher": policies[0],
        "bge_parity": summary["bge_parity"], "gemma_parity": {n: {k: v for k, v in d.items() if "difference" in k or "mismatch" in k}
            for n, d in summary["gemma"].items()}, "benchmark_wall_seconds": summary["benchmark_wall_seconds"],
        "bootstrap_note": "Paired case bootstrap; conditional on fixed selected policy, no selection correction, no timing/price uncertainty"})
    from cost_report import render
    render(out, cfg, policies, training, envelopes)
    print(json.dumps({"output": str(out), "teacher_cost": policies[0]["total_cost_usd"], "optimal": envelopes}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path, default=ROOT / "result/phase-2-cost-analysis/benchmark")
    p.add_argument("--output", type=Path, default=ROOT / "result/phase-2-cost-analysis")
    p.add_argument("--horizon", type=int, default=5000)
    p.add_argument("--gpu-hourly-usd", type=float, default=.50)
    p.add_argument("--utilization", type=float, default=1.)
    p.add_argument("--cache-fraction", type=float, default=0.)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--teacher-input-per-million", type=float, default=.15)
    p.add_argument("--teacher-cached-per-million", type=float, default=.003)
    p.add_argument("--teacher-output-per-million", type=float, default=.60)
    args = p.parse_args()
    if args.horizon <= 0 or args.gpu_hourly_usd <= 0 or not 0 < args.utilization <= 1 or not 0 <= args.cache_fraction <= 1 or args.bootstrap < 1:
        p.error("Invalid horizon, rate, utilization, cache fraction, or bootstrap count")
    if min(args.teacher_input_per_million, args.teacher_cached_per_million, args.teacher_output_per_million) <= 0:
        p.error("Teacher prices must be positive")
    main(args)
