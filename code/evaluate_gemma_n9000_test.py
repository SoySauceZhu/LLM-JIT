"""Reuse the frozen Test runner for timed Gemma3 n9000 pure and gated evaluation."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import evaluate_frozen_test as original
from run_store import file_sha256, single_runner
from student_baseline import adapter_identity


OUT = original.ROOT / "result/test-expanded/gemma-n9000-timed"
ADAPTER = original.ROOT / "output/lora/gemma3-270m-it_v3_n9000"
GATE = 0.92
GATED_ID = "gemma_n9000_gate_092"
PURE_ID = "gemma_n9000_pure"
EXPECTED_ADAPTER = {
    "adapter_config.json": "c5d63ac3a47a7d2d08a394a366cb070dc1daa8807c26094fea4de480f0a12adb",
    "adapter_model.safetensors": "a3535c5700c74779f5314e5f1048d6324e8331d674ea7f8d76571e93868c1b40",
}


def prepare(out, adapter):
    parent = original.load_protocol(original.OUT)
    if adapter_identity(adapter, "gemma3-270m-it") != EXPECTED_ADAPTER:
        raise ValueError("Expected the original n9000 adapter used for Validation and pure Test")

    validation = [row for row in original.csv_rows(original.PHASE2 / "policies.csv")
                  if row["model"] == "gemma" and row["n_train"] == "9000" and float(row["threshold"]) > 0]
    best = min(validation, key=lambda row: (-float(row["accuracy"]), float(row["total_cost_usd"])))
    if float(best["threshold"]) != GATE:
        raise ValueError("Archived Validation selection does not reproduce threshold 0.92")

    sources = dict(parent["source_sha256"])
    for path in (original.OUT / "protocol.json", original.OUT / "protocol.sha256", Path(__file__).resolve()):
        sources[original.relative(path)] = file_sha256(path)
    now = datetime.now(timezone.utc)
    protocol = {
        **parent,
        "frozen_at_utc": now.isoformat(),
        "experiment_date_local": now.astimezone(ZoneInfo("America/Los_Angeles")).date().isoformat(),
        "status": "frozen_before_supplemental_confidence_and_timing",
        "parent_protocol_sha256": file_sha256(original.OUT / "protocol.json"),
        "prior_test_pure_available": True,
        "policies": [{"policy_id": GATED_ID, "model": "gemma", "n_train": 9000, "threshold": GATE,
                      "role": "supplemental_gated", "selection": "Maximum October Validation accuracy; lowest cost tie-break",
                      "validation_evidence": best}],
        "models": {"gemma": dict(parent["models"]["gemma"], n_train=9000)},
        "source_sha256": sources,
        "adapter_sha256": EXPECTED_ADAPTER,
        "analysis": {**parent["analysis"], "horizons": [2024, 5000, 10000]},
    }
    out.mkdir(parents=True, exist_ok=True)
    with single_runner(out):
        path = out / "protocol.json"
        if path.exists():
            frozen = original.load_protocol(out)
            protocol["frozen_at_utc"] = frozen["frozen_at_utc"]
            protocol["experiment_date_local"] = frozen["experiment_date_local"]
            if protocol != frozen:
                raise ValueError("Supplemental protocol already exists with a different configuration")
        else:
            original.write_json(path, protocol)
            (out / "protocol.sha256").write_text(file_sha256(path) + "\n")
    print(f"Frozen n9000 and threshold {GATE} against {len(protocol['cases'])} Test cases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "infer"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.output, args.adapter)
        return
    protocol = original.load_protocol(args.output)
    if protocol["adapter_sha256"] != EXPECTED_ADAPTER or protocol["policies"][0]["threshold"] != GATE:
        raise ValueError("Unexpected supplemental configuration")
    original.ADAPTER = args.adapter
    original.infer(args.output, "gemma")


if __name__ == "__main__":
    main()
