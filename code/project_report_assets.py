"""Build integrated-report figures and tables from frozen experiment outputs."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation import score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result/project-report"
PHASE2 = ROOT / "result/phase-2-cost-analysis"
SIZES = (0, 100, 200, 500, *range(1000, 9001, 1000))
SOURCES = {}


def read(path):
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(headers, data):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
                      *("| " + " | ".join(map(str, r)) + " |" for r in data)])


def main():
    OUT.mkdir(exist_ok=True)
    teacher_all = read(ROOT / "output/baseline_v3/teacher_deepseek-v4.1-flash-1017_all/predictions.csv")
    teacher = [r for r in teacher_all if r["split"] == "validation"]
    ids = [r["complaint_id"] for r in teacher]
    ts = score(teacher, "teacher_label", paired=True)
    bge = read(ROOT / "result/validation/bge-small-en-v1.5-v3-embedding-lr/predictions.csv")
    scores = {}
    for family in ("gemma", "qwen", "bge"):
        for n in SIZES:
            if family == "bge":
                data = [r for r in bge if int(r["n_train"]) == n]
                field = "five_way_label"
            else:
                if family == "gemma":
                    name = f"output/lora_eval/gemma3-270m-it_v3_n{n:04d}_validation" if n else "output/baseline_v3/student_gemma3-270m-it_validation_cuda_run3"
                else:
                    name = f"output/lora_eval/qwen3-0.6b_v3_n{n:04d}_fp16_mixed_mb2_validation" if n else "output/baseline_v3/student_qwen3-0.6b_validation_cuda"
                data = read(ROOT / name / "predictions.csv")
                field = "student_label"
            assert [r["complaint_id"] for r in data] == ids
            assert all(r["reference_label"] == t["reference_label"] and r["teacher_label"] == t["teacher_label"] for r, t in zip(data, teacher))
            scores[f"{family}_{n}"] = score(data, field, paired=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": .18, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.1))
    for ax, metric, title in zip(axes, ("accuracy", "macro_f1", "teacher_agreement_all_cases"), ("CFPB accuracy", "Macro-F1", "Teacher agreement")):
        for family, color, label in (("gemma", "#008779", "Gemma3 270M LoRA"), ("qwen", "#ae684b", "Qwen3 0.6B LoRA"), ("bge", "#245db3", "BGE + LR")):
            ax.plot(SIZES, [scores[f"{family}_{n}"][metric] for n in SIZES], "o-", color=color, ms=3, label=label)
        ax.axhline(ts[metric], color="#65717b", ls="--", label="Teacher")
        if metric == "macro_f1":
            ax.axhline(.6633, color="#a179a5", ls=":", label="Quality floor 0.6633")
        ax.set(xlabel="Teacher labels used for training", ylabel=title, ylim=(0, 1.02))
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Student learning curves on the same 1,013 validation cases", fontsize=15)
    fig.text(.02, .015, "Strict generated labels for Gemma3/Qwen3; five-way LR labels. Different training hardware/configurations; one seed per curve.", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .94))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"learning_curves.{ext}", dpi=180)
    plt.close(fig)
    chosen = [("DeepSeek Teacher", ts), ("Gemma3 n8000", scores["gemma_8000"]),
              ("Qwen3 n8000", scores["qwen_8000"]), ("BGE + LR n7000", scores["bge_7000"])]
    matrix = np.array([[s["per_class"][c]["recall"] for c in "ABCDE"] for _, s in chosen])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for i in range(4):
        for j in range(5):
            ax.text(j, i, f"{matrix[i,j]:.1%}", ha="center", va="center", color="white" if matrix[i,j] > .6 else "#142d38")
    ax.set(xticks=range(5), xticklabels=[f"{c}\nn={ts['per_class'][c]['support']}" for c in "ABCDE"],
           yticks=range(4), yticklabels=[n for n, _ in chosen], xlabel="CFPB reference class and support")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Recall")
    fig.suptitle("Minority-class recall at each family's best-accuracy standard checkpoint", fontsize=13)
    fig.text(.02, .015, "Checkpoints selected retrospectively on validation accuracy. A–E definitions are given in the report.", fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, .94))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"class_recall.{ext}", dpi=180)
    plt.close(fig)
    tables = {}
    tables["partition"] = table(["分区", "样本数", "A", "B", "C", "D", "E"], [
        [split, len(group := [r for r in teacher_all if r["split"] == split]),
         *(sum(r["reference_label"] == c for r in group) for c in "ABCDE")]
        for split in ("history", "validation", "test")])
    tables["learning"] = table(["n", "Gemma3 LoRA", "Qwen3 LoRA", "BGE + LR"], [
        [n, *(f'{scores[f"{f}_{n}"]["accuracy"]:.2%} / {scores[f"{f}_{n}"]["macro_f1"]:.4f} / {scores[f"{f}_{n}"]["teacher_agreement_all_cases"]:.2%}' for f in ("gemma", "qwen", "bge"))]
        for n in SIZES])
    tables["recall"] = table(["模型", "A Recall", "B Recall", "C Recall", "D Recall", "E Recall"],
                             [[name, *(f'{s["per_class"][c]["recall"]:.2%}' for c in "ABCDE")] for name, s in chosen])
    policies = {r["policy_id"]: r for r in read(PHASE2 / "policies.csv")}
    selected = [("全部 Teacher", "teacher"), ("Gemma3 n8000，无门控", "gemma_n8000_t0.000"),
        ("Gemma3 n9000，无门控", "gemma_n9000_t0.000"), ("BGE n7000，无门控", "bge_n7000_t0.000"),
        ("BGE n9000，无门控", "bge_n9000_t0.000"), ("Gemma3 n2000，τ=0.73", "gemma_n2000_t0.730"),
        ("BGE n9000，τ=0.60", "bge_n9000_t0.600"), ("BGE n9000，τ=0.64", "bge_n9000_t0.640"),
        ("BGE n9000，τ=0.68", "bge_n9000_t0.680"), ("Gemma3 n1000，τ=0.96", "gemma_n1000_t0.960")]
    tables["cost"] = table(["策略", "总费用", "节省", "Accuracy", "Macro-F1", "Teacher 调用比例", "回本请求数"], [
        [label, f'${float(p["total_cost_usd"]):.4f}', f'{float(p["savings_percent"]):.2f}%', f'{float(p["accuracy"]):.2%}',
         f'{float(p["macro_f1"]):.4f}', f'{float(p["fallback_rate"]):.2%}', p["break_even_requests"] or "不适用"]
        for label, ident in selected for p in [policies[ident]]])
    training = read(PHASE2 / "training_costs.csv")
    tables["training"] = table(["n", "Gemma 优化秒数", "Gemma 固定费用", "BGE LR 拟合秒数", "BGE 固定费用"], [
        [n, f'{float(g["training_seconds"]):.2f}', f'${float(g["fixed_cost_no_gate_usd"]):.5f}',
         f'{float(b["training_seconds"]):.4f}', f'${float(b["fixed_cost_no_gate_usd"]):.5f}'] for n in SIZES
        for g in [next(r for r in training if r["model"] == "gemma" and int(r["n_train"]) == n)]
        for b in [next(r for r in training if r["model"] == "bge" and int(r["n_train"]) == n)]])
    def dump(name, value):
        (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    dump("evidence.json", {"teacher": ts, "students": scores})
    dump("tables.json", tables)
    dump("source_sha256.json", SOURCES)
    report = ROOT / "result/project-report.md"
    if report.exists():
        text = report.read_text()
        for key, value in tables.items():
            text = text.replace("{{table:" + key + "}}", value)
        report.write_text(text)
    print(f"Verified 39 Student checkpoints; generated figures and tables in {OUT}")


if __name__ == "__main__":
    main()
