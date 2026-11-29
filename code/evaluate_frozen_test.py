"""Frozen, resumable held-out evaluation. No fitting, threshold search or API calls.

prepare -> infer (original CUDA host) -> analyze (offline).
The protocol is immutable; rep 0 supplies quality, all 3 reps supply timing.
"""

import argparse
from contextlib import closing
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from mortgage_data import load_cohort, select_rows
from mortgage_prompt import LABELS, ROOT
from run_store import file_sha256, read_config, single_runner

OUT = ROOT / "result/test-final"
TEACHER = ROOT / "output/baseline_v3/teacher_deepseek-v4.1-flash-1017_all"
ADAPTER = ROOT / "output/lora/gemma3-270m-it_v3_n1000"
HEAD = ROOT / "result/validation/bge-small-en-v1.5-v3-embedding-lr/models/n9000.json"
PHASE2 = ROOT / "result/phase-2-cost-analysis"
POLICIES = [
    {"policy_id": "gemma_quality", "model": "gemma", "n_train": 1000, "threshold": .96,
     "role": "primary_quality", "selection": "Validation maximum accuracy subject to macro-F1 >= 0.6633; lowest cost tie-break"},
    {"policy_id": "bge_cost", "model": "bge", "n_train": 9000, "threshold": .60,
     "role": "primary_cost", "selection": "Validation minimum cost subject to macro-F1 >= 0.6633"},
    {"policy_id": "bge_balanced", "model": "bge", "n_train": 9000, "threshold": .68,
     "role": "secondary_balanced", "selection": "User-approved Validation balance: teacher-level accuracy with lower modeled cost"},
]
COST = {"gpu_hourly_usd": .5, "utilization": 1., "teacher_input_per_million": .15,
        "teacher_cached_per_million": .003, "teacher_output_per_million": .6,
        "cache_fraction": 0., "horizon": 5000, "price_snapshot": "2026-11-27"}


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def relative(path):
    return str(Path(path).relative_to(ROOT))


def routed_label(label, confidence, teacher, threshold):
    import math
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Invalid confidence")
    fallback = confidence < threshold
    return teacher if fallback else label, fallback


def verify_hashes(hashes):
    for name, expected in hashes.items():
        path = ROOT / name
        if not path.is_file() or file_sha256(path) != expected:
            raise ValueError(f"Frozen source changed or missing: {name}")


def validate_head(head):
    import numpy as np
    from mortgage_embedding import MODEL, REVISION
    if (head["embedding_model"], head["embedding_revision"], head["n_train"], head["classes"]) != (
            MODEL, REVISION, 9000, list(LABELS)):
        raise ValueError("Unexpected frozen LR identity")
    for key, shape in (("coef", (5, 384)), ("intercept", (5,))):
        a = np.asarray(head[key])
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError("Invalid LR parameters")


def prepare(out):
    if (out / "protocol.json").exists():
        raise ValueError("Protocol already frozen; do not overwrite")
    cohort = load_cohort()
    rows = select_rows(cohort, "test")
    teacher_config = read_config(TEACHER)
    teacher_manifest = {r["complaint_id"]: r for r in teacher_config["cases"]}
    teacher_rows = {r["complaint_id"]: r for r in csv_rows(TEACHER / "predictions.csv")}
    with closing(sqlite3.connect((TEACHER / "run.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        usage = {cid: (inp, output, count) for cid, inp, output, count in db.execute(
            "SELECT complaint_id, SUM(COALESCE(prompt_tokens,0)), SUM(COALESCE(completion_tokens,0)), COUNT(*) FROM attempts GROUP BY complaint_id")}
    cases = []
    for row in rows:
        cid = row["complaint_id"]
        t, m = teacher_rows[cid], teacher_manifest[cid]
        if t["status"] not in ("ok", "invalid") or any(
                row[k] != t[k] or row[k] != str(m[k]) for k in ("split", "reference_label", "sequence_no")):
            raise ValueError(f"Teacher alignment/terminal status mismatch: {cid}")
        cases.append({**m, "full_input_sha256": row["text_sha256"], "teacher_label": t["teacher_label"],
                      "teacher_status": t["status"], "teacher_input_tokens": usage[cid][0],
                      "teacher_output_tokens": usage[cid][1], "teacher_attempts": usage[cid][2]})
    valid_history = [r["complaint_id"] for r in select_rows(cohort, "history")
                     if teacher_rows[r["complaint_id"]]["teacher_label"] in LABELS][:20]
    phase_rows = csv_rows(PHASE2 / "policies.csv")
    selected = []
    for p in POLICIES:
        matches = [r for r in phase_rows if r["model"] == p["model"] and int(r["n_train"]) == p["n_train"]
                   and r["threshold"] and float(r["threshold"]) == p["threshold"]]
        if len(matches) != 1:
            raise ValueError("Validation selection evidence is not unique")
        selected.append({**p, "validation_evidence": matches[0]})
    validate_head(json.loads(HEAD.read_text()))
    files = [ROOT / "data/mortgage_complaint.csv", ROOT / "pyproject.toml", ROOT / "uv.lock",
             TEACHER / "run.sqlite", TEACHER / "predictions.csv", HEAD,
             ADAPTER / "adapter_config.json", ADAPTER / "training.json",
             PHASE2 / "policies.csv", PHASE2 / "training_costs.csv", PHASE2 / "batch1_replay_policies.csv"]
    # Freeze the inference implementation and dependencies before any Test execution.
    files += sorted((ROOT / "code").glob("*.py"))
    files += sorted((ROOT / "code/prompts").glob("*"))
    hashes = {relative(p): file_sha256(p) for p in files if p.is_file()}
    adapter_hashes = json.loads((ADAPTER / "training.json").read_text())["adapter_files_sha256"]
    protocol = {"schema_version": 1, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                "experiment_date_local": "2026-11-29", "status": "frozen_before_student_test_inference",
                "selection_data": "October 2024 Validation only (1013 cases)",
                "evaluation_data": "November-December 2024 chronological Test (2024 cases)",
                "teacher_test_already_available": True,
                "policies": selected, "cost": COST, "cases": cases, "warmup_history_ids": valid_history,
                "ordered_test_ids_sha256": hashlib.sha256("".join(r["complaint_id"] + "\n" for r in cases).encode()).hexdigest(),
                "source_sha256": hashes,
                "adapter_sha256": adapter_hashes,
                "models": {"gemma": {"model": "google/gemma-3-270m-it", "revision": "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3",
                                     "dtype": "float32", "batch_size": 1, "n_train": 1000, "prompt": "v3", "max_attempts": 2,
                                     "confidence": "independent first-token forward, five-label softmax; also record vocabulary label mass"},
                           "bge": {"model": "BAAI/bge-small-en-v1.5", "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
                                   "dtype": "float16", "batch_size": 1, "n_train": 9000, "features": "full text; 510-token chunks; token-weighted normalized CLS; 384 dimensions"}},
                "execution": {"gpu": "Quadro RTX 6000", "repetitions": 3, "quality_rep": 0, "cpu_threads": 4,
                              "warmup_per_rep": 20, "timing": "CUDA-synchronized wall time; load/warmup excluded; preprocessing included",
                              "retry": "at most two completed strict generations; unexpected runtime errors stop for resume",
                              "resume": "per-case/stage SQLite commits; completed stages never rerun"},
                "gate_rule": "confidence < threshold forwards to archived Teacher; equality retains Student; invalid is an error; no forced invalid fallback",
                "analysis": {"bootstrap_repetitions": 2000, "bootstrap_seed": 42, "bootstrap": "paired cases, percentile 95% intervals",
                             "error_cost_usd": [0, .001, .01, .1, 1], "horizons": [2024, 5000],
                             "fixed_cost": "reuse phase-2 training, preparation, deployment and Validation; Test research/repetitions excluded",
                             "no_test_selection": True, "no_retraining": True, "no_teacher_api": True,
                             "no_threshold_search": True, "rep0_quality_all_reps_mean_timing": True}}
    write_json(out / "protocol.json", protocol)
    (out / "protocol.sha256").write_text(file_sha256(out / "protocol.json") + "\n")
    print(f"Frozen {len(cases)} Test IDs and {len(hashes)} source hashes: {out / 'protocol.json'}")


def load_protocol(out, *, sources=True):
    path = out / "protocol.json"
    if file_sha256(path) != (out / "protocol.sha256").read_text().strip():
        raise ValueError("Protocol digest mismatch")
    p = json.loads(path.read_text())
    if len(p["cases"]) != 2024 or len({r["complaint_id"] for r in p["cases"]}) != 2024:
        raise ValueError("Incomplete or duplicate Test manifest")
    if sources:
        verify_hashes(p["source_sha256"])
    return p


class Ledger:
    def __init__(self, path, digest):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS records (model TEXT, rep INTEGER, cid TEXT, stage TEXT, payload TEXT NOT NULL, PRIMARY KEY(model,rep,cid,stage))")
        self.db.execute("CREATE TABLE IF NOT EXISTS sessions (id INTEGER PRIMARY KEY, model TEXT, rep INTEGER, payload TEXT NOT NULL)")
        old = self.db.execute("SELECT value FROM meta WHERE key='protocol_sha256'").fetchone()
        if old and old[0] != digest:
            self.db.close()
            raise ValueError("Resume protocol mismatch")
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('protocol_sha256', ?)", (digest,))
        self.db.commit()

    def get(self, model, rep, cid, stage):
        row = self.db.execute("SELECT payload FROM records WHERE model=? AND rep=? AND cid=? AND stage=?", (model, rep, cid, stage)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, model, rep, cid, stage, value):
        self.db.execute("INSERT INTO records VALUES (?, ?, ?, ?, ?)", (model, rep, cid, stage, json.dumps(value, allow_nan=False)))
        self.db.commit()


def infer(out, which):
    import torch
    from benchmark_costs import Encoder, tick
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from mortgage_data import prepare_cases, TOKENIZER, REVISION
    from mortgage_prompt import build_messages, load_prompt, parse_label
    from student_baseline import load_student, student_config, load_teacher_labels, predict_once, adapter_identity
    from student_confidence import label_confidence
    from student_embedding_lr import predict_head

    p = load_protocol(out)
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != p["execution"]["gpu"]:
        raise ValueError("The frozen original GPU is required")
    if adapter_identity(ADAPTER, "gemma3-270m-it") != p["adapter_sha256"]:
        raise ValueError("Adapter hash mismatch")
    head = json.loads(HEAD.read_text())
    validate_head(head)
    torch.set_num_threads(4)
    cohort = load_cohort()
    test = select_rows(cohort, "test")
    by_id = {r["complaint_id"]: r for r in cohort}
    warm = [by_id[cid] for cid in p["warmup_history_ids"]]
    clipper = Tokenizer.from_file(hf_hub_download(TOKENIZER, "tokenizer.json", revision=REVISION))
    prepared = prepare_cases(test, tokenizer=clipper)
    prompt = load_prompt("v3")
    teacher, status = load_teacher_labels(TEACHER, student_config(prepared, "test", prompt), required=True)
    if status != "complete":
        raise ValueError("Teacher pairing incomplete")
    for source, case, frozen in zip(test, prepared, p["cases"], strict=True):
        if any(case[k] != frozen[k] for k in ("complaint_id", "input_sha256", "reference_label", "split")) or (
                source["text_sha256"] != frozen["full_input_sha256"] or teacher[case["complaint_id"]] != frozen["teacher_label"]):
            raise ValueError("Prepared Test source differs from frozen identity")
    with single_runner(out):
        ledger = Ledger(out / "run.sqlite", file_sha256(out / "protocol.json"))
        try:
            for kind in ("bge", "gemma") if which == "all" else (which,):
                for rep in range(3):
                    pending = [i for i, r in enumerate(test) if ledger.get(kind, rep, r["complaint_id"], "complete") is None]
                    if not pending:
                        print(f"{kind} rep={rep} already complete", flush=True)
                        continue
                    start = tick()
                    if kind == "bge":
                        enc = Encoder()
                    else:
                        model, tokenizer, settings, ids = load_student("gemma3-270m-it", "cuda", adapter=ADAPTER)
                    load_seconds = tick() - start

                    def bge_once(row):
                        start = tick()
                        vectors = enc.encode([row["text"]], 1)
                        embedding_seconds = tick() - start
                        start = time.perf_counter()
                        probs = predict_head(vectors, head)[0]
                        label, confidence = LABELS[int(probs.argmax())], float(probs.max())
                        head_seconds = time.perf_counter() - start
                        return {"student_label": label, "confidence": confidence, "status": "ok", "attempts": 1,
                                "embedding_seconds": embedding_seconds, "head_seconds": head_seconds,
                                "strict_seconds": embedding_seconds + head_seconds, "confidence_seconds": 0.,
                                "preprocess_seconds": 0., "label_mass": None,
                                **{f"p_{c}": float(v) for c, v in zip(LABELS, probs, strict=True)}}

                    def conf_once(messages):
                        start = tick()
                        with torch.inference_mode():
                            inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                                    return_tensors="pt", return_dict=True)
                            inputs = {k: v.to(model.device) for k, v in inputs.items()}
                            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
                            values = label_confidence(logits, ids)
                        return {**values, "confidence_seconds": tick() - start}

                    start = tick()
                    for row in warm:
                        if kind == "bge":
                            bge_once(row)
                        else:
                            case = prepare_cases([row], tokenizer=clipper)[0]
                            messages = build_messages(case["text"], prompt)
                            for _ in range(2):
                                prediction = predict_once(model, tokenizer, settings, ids, messages)
                                if parse_label(prediction["raw_reply"]):
                                    break
                            conf_once(messages)
                    warmup_seconds = tick() - start
                    session = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "load_seconds": load_seconds,
                               "warmup_seconds": warmup_seconds, "warmup_count": len(warm), "pending_cases": len(pending),
                               "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda}
                    ledger.db.execute("INSERT INTO sessions(model,rep,payload) VALUES (?,?,?)", (kind, rep, json.dumps(session)))
                    ledger.db.commit()
                    for i in pending:
                        row, frozen = test[i], p["cases"][i]
                        cid = row["complaint_id"]
                        if kind == "bge":
                            values = bge_once(row)
                        else:
                            start = time.perf_counter()
                            case = prepare_cases([row], tokenizer=clipper)[0]
                            messages = build_messages(case["text"], prompt)
                            prep = {"seconds": time.perf_counter() - start}
                            previous = ledger.get(kind, rep, cid, "preprocess")
                            if previous is None:
                                ledger.put(kind, rep, cid, "preprocess", prep)
                            else:
                                prep = previous
                            attempts = []
                            for j in range(2):
                                attempt = ledger.get(kind, rep, cid, f"attempt{j}")
                                if attempt is None:
                                    start = tick()
                                    prediction = predict_once(model, tokenizer, settings, ids, messages)
                                    attempt = {**prediction, "seconds": tick() - start,
                                               "label": parse_label(prediction["raw_reply"]) or ""}
                                    ledger.put(kind, rep, cid, f"attempt{j}", attempt)
                                attempts.append(attempt)
                                if attempt["label"]:
                                    break
                            confidence = conf_once(messages)
                            values = {**confidence, "student_label": attempts[-1]["label"], "raw_attempts": attempts,
                                      "status": "ok" if attempts[-1]["label"] else "invalid", "attempts": len(attempts),
                                      "preprocess_seconds": prep["seconds"], "strict_seconds": sum(a["seconds"] for a in attempts),
                                      "strict_label_probability": confidence.get("p_" + attempts[-1]["label"])}
                        values["pure_seconds"] = values["preprocess_seconds"] + values["strict_seconds"]
                        values["gated_seconds"] = values["pure_seconds"] + values["confidence_seconds"]
                        routes = {policy["policy_id"]: dict(zip(("final_label", "fallback"), routed_label(
                            values["student_label"], values["confidence"], frozen["teacher_label"], policy["threshold"])))
                                  for policy in p["policies"] if policy["model"] == kind}
                        record = {"model": kind, "n_train": p["models"][kind]["n_train"], "rep": rep,
                                  **{k: frozen[k] for k in ("complaint_id", "reference_label", "teacher_label", "input_sha256",
                                                           "full_input_sha256", "teacher_input_tokens", "teacher_output_tokens")},
                                  "split": "test", **values, "routes": routes}
                        ledger.put(kind, rep, cid, "complete", record)
                        if (i + 1) % 100 == 0 or i == len(test) - 1:
                            print(f"{kind} rep={rep} {i+1}/{len(test)}", flush=True)
                    if kind == "bge":
                        del enc
                    else:
                        del model, tokenizer
                    gc.collect()
                    torch.cuda.empty_cache()
        finally:
            ledger.db.close()
    print("Inference stages complete; run analyze only after all six model/repetition runs finish.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "infer", "analyze"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--model", choices=("all", "bge", "gemma"), default="all")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.output)
    elif args.stage == "infer":
        infer(args.output, args.model)
    else:
        from frozen_test_report import analyze
        analyze(args.output)


if __name__ == "__main__":
    main()
