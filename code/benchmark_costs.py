"""Measure missing deployment costs on the original Quadro RTX 6000.

No optimizer steps, API requests, or changes to archived models/predictions.
Run with HF_HUB_OFFLINE=1 and the original cached model revisions.
"""

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from mortgage_embedding import MODEL, REVISION, DIMENSION, MAX_LENGTH
from mortgage_data import prepare_cases
from mortgage_prompt import LABELS, build_messages, load_prompt
from student_baseline import load_student
from student_confidence import label_confidence
from student_embedding_lr import SIZES, load_inputs, predict_head
from run_store import file_sha256


ROOT = Path(__file__).resolve().parents[1]
BGE = ROOT / "result/validation/bge-small-en-v1.5-v3-embedding-lr"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def checkpoint(out, summary, rows):
    write_json(out / "progress.json", summary)
    with (out / "per_case.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Encoder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True)
        self.model.eval().to(device="cuda", dtype=torch.float16)

    @torch.inference_mode()
    def encode(self, texts, batch_size):
        tok = self.tokenizer
        size = MAX_LENGTH - tok.num_special_tokens_to_add(pair=False)
        tokens = tok(texts, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        chunks = [(i, len(content), [tok.cls_token_id, *content, tok.sep_token_id])
                  for i, ids in enumerate(tokens) for j in range(0, len(ids), size)
                  if (content := ids[j:j + size])]
        chunks.sort(key=lambda x: x[1])
        vectors = np.zeros((len(texts), DIMENSION), dtype=np.float32)
        for start in range(0, len(chunks), batch_size):
            group = chunks[start:start + batch_size]
            inputs = tok.pad([{"input_ids": ids} for _, _, ids in group],
                             pad_to_multiple_of=8, return_tensors="pt").to("cuda")
            cls = self.model(**inputs).last_hidden_state[:, 0, :].float()
            unit = torch.nn.functional.normalize(cls, p=2, dim=1).cpu().numpy()
            for (owner, count, _), vector in zip(group, unit, strict=True):
                vectors[owner] += count * vector
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def cold(kind, path):
    start = tick()
    if kind == "bge":
        model = Encoder()
    else:
        adapter = ROOT / "output/lora/gemma3-270m-it_v3_n9000" if kind == "gemma_adapter" else None
        model, tokenizer, _, _ = load_student("gemma3-270m-it", "cuda", adapter=adapter)
        if kind == "gemma_train":
            from student_lora import add_lora
            model, _ = add_lora(model, 8, 16, 0.05)
    seconds = tick() - start
    write_json(path, {"kind": kind, "seconds": seconds})


def main(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise ValueError("Use a new output directory; existing benchmark is immutable")
    gpu = torch.cuda.get_device_name(0)
    if gpu != "Quadro RTX 6000":
        raise ValueError(f"Expected original GPU, got {gpu}")
    started = time.perf_counter()
    summary = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
               "repetitions": args.repetitions, "cpu_threads": 4,
               "benchmark_sha256": file_sha256(Path(__file__)),
               "cold_load_note": "Fresh Python process, cached local weights, warm OS page cache; CUDA initialized before load timer",
               "cold_loads": {}, "bge_prefix": {}, "gemma": {}}
    for kind in ("bge", "gemma_base", "gemma_adapter", "gemma_train"):
        times = []
        for rep in range(args.repetitions):
            path = out / f"cold_{kind}_{rep}.json"
            subprocess.run([sys.executable, __file__, "--cold", kind, "--output", str(path)], check=True)
            times.append(json.loads(path.read_text())["seconds"])
        summary["cold_loads"][kind] = times
        print("cold", kind, times, flush=True)
    begin = time.perf_counter()
    history, validation, descriptions, _, hashes = load_inputs()
    summary["input_audit_seconds"] = time.perf_counter() - begin
    summary["source_sha256"] = hashes
    enc = Encoder()
    enc.encode([validation[0]["text"]] * 4, 1)
    heads = {n: json.loads((BGE / f"models/n{n:04d}.json").read_text()) for n in SIZES}
    head_save = {}
    for n in SIZES:
        times = []
        texts = [r["text"] for r, _ in history[:n]] if n else list(descriptions.values())
        for rep in range(args.repetitions):
            start = tick()
            enc.encode(texts, 64)
            times.append(tick() - start)
        summary["bge_prefix"][str(n)] = times
        with TemporaryDirectory(dir=out) as temp:
            start = time.perf_counter()
            write_json(Path(temp) / "head.json", heads[n])
            head_save[str(n)] = time.perf_counter() - start
        print("bge prefix", n, times, flush=True)
    summary["bge_head_save_seconds"] = head_save
    archived = read_csv(BGE / "predictions.csv")
    archived = {(int(r["n_train"]), r["complaint_id"]): r for r in archived}
    per_case = []
    checks = {}
    batch_times = []
    for rep in range(args.repetitions):
        start = tick()
        batch_vectors = enc.encode([r["text"] for r in validation], 64)
        batch_times.append(tick() - start)
        serial_vectors = []
        for row in validation:
            start = tick()
            vec = enc.encode([row["text"]], 1)
            elapsed = tick() - start
            serial_vectors.append(vec[0])
            # Each head is measured separately; only the deployed head is charged.
            for n, head in heads.items():
                t = time.perf_counter()
                p = predict_head(vec, head)[0]
                label, confidence = LABELS[int(p.argmax())], float(p.max())
                head_s = time.perf_counter() - t
                per_case.append({"model": "bge", "n_train": n, "rep": rep,
                                 "complaint_id": row["complaint_id"], "embedding_seconds": elapsed,
                                 "head_seconds": head_s, "seconds": elapsed + head_s,
                                 "label": label, "confidence": confidence})
        for n, head in heads.items():
            p = predict_head(np.array(serial_vectors), head)
            expected = np.array([[float(archived[n, row["complaint_id"]][f"p_{c}"]) for c in LABELS]
                                 for row in validation])
            checks[f"{n}_{rep}"] = {"max_probability_difference": float(abs(p - expected).max()),
                                    "label_mismatches": int((p.argmax(1) != expected.argmax(1)).sum()),
                                    "batch64_max_probability_difference": float(abs(predict_head(batch_vectors, head) - expected).max())}
        print("bge validation repetition", rep, flush=True)
    summary["bge_validation_batch64_seconds"] = batch_times
    summary["bge_parity"] = checks
    checkpoint(out, summary, per_case)
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    # Exact original preprocessing, measured separately from each forward.
    t = time.perf_counter()
    cases = prepare_cases(validation)
    summary["gemma_validation_prepare_seconds"] = time.perf_counter() - t
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from mortgage_data import TOKENIZER, REVISION as CLIP_REVISION
    t = time.perf_counter()
    clip_tokenizer = Tokenizer.from_file(hf_hub_download(TOKENIZER, "tokenizer.json", revision=CLIP_REVISION))
    summary["clip_tokenizer_load_seconds"] = time.perf_counter() - t
    clip_times = {r["complaint_id"]: [] for r in validation}
    for rep in range(args.repetitions):
        for row in validation:
            t = time.perf_counter()
            prepare_cases([row], tokenizer=clip_tokenizer)
            clip_times[row["complaint_id"]].append(time.perf_counter() - t)
    summary["clipping_seconds_per_case"] = clip_times
    prompt = load_prompt("v3")
    from student_lora import read_training_rows, prepare_examples
    for n in SIZES[1:]:
        adapter = ROOT / f"output/lora/gemma3-270m-it_v3_n{n:04d}"
        model, tok, _, label_ids = load_student("gemma3-270m-it", "cuda", adapter=adapter)
        t = time.perf_counter()
        rows, _ = read_training_rows(ROOT / f"data/lora/teacher_deepseek-v4.1-flash-1017_v3/history_n{n:04d}.csv")
        examples, _, _ = prepare_examples(rows, tok, model.config.max_position_embeddings)
        prep_s = time.perf_counter() - t
        del examples, rows
        with TemporaryDirectory(dir=out) as temp:
            t = tick()
            model.save_pretrained(temp, safe_serialization=True, save_embedding_layers=False)
            save_s = tick() - t
        expected = read_csv(ROOT / f"output/confidence/gemma3-270m-it-v3-lora-curve/n{n:04d}/gemma3-270m-it_v3_n{n:04d}_validation.csv")
        expected = {r["complaint_id"]: r for r in expected}

        @torch.inference_mode()
        def score_one(case):
            inputs = tok.apply_chat_template(build_messages(case["text"], prompt),
                        add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
            return label_confidence(logits, label_ids)

        for _ in range(4):
            score_one(cases[0])
        max_diff, mismatch, totals = 0.0, 0, []
        for rep in range(args.repetitions):
            total = 0
            for case in cases:
                start = tick()
                result = score_one(case)
                elapsed = tick() - start
                total += elapsed
                old = expected[case["complaint_id"]]
                max_diff = max(max_diff, abs(result["confidence"] - float(old["confidence"])))
                mismatch += result["five_way_label"] != old["five_way_label"]
                per_case.append({"model": "gemma", "n_train": n, "rep": rep,
                                 "complaint_id": case["complaint_id"], "embedding_seconds": 0,
                                 "head_seconds": 0, "seconds": elapsed,
                                 "label": result["five_way_label"], "confidence": result["confidence"]})
            totals.append(total)
            print("gemma", n, "repetition", rep, "seconds", total, flush=True)
        summary["gemma"][str(n)] = {"preparation_seconds": prep_s, "save_seconds": save_s,
                                    "forward_seconds": totals, "max_confidence_difference": max_diff,
                                    "label_mismatches": mismatch}
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
        checkpoint(out, summary, per_case)
    summary["benchmark_wall_seconds"] = time.perf_counter() - started
    write_json(out / "summary.json", summary)
    print("Complete", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--cold", choices=("bge", "gemma_base", "gemma_adapter", "gemma_train"))
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    torch.set_num_threads(4)
    if args.cold:
        cold(args.cold, args.output)
    else:
        main(args)
