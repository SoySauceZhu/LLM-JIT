"""Build the standalone figures and source tables for the 13-slide LLM-JIT deck."""

from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "result"
TEST = RESULT / "test-final"
SUPPLEMENT = RESULT / "test-expanded/gemma-n9000-timed"
OUT = RESULT / "presentation/figures-13-slide"
DATA = OUT / "data"
INK = "#102b36"
MUTED = "#465e66"
GRID = "#dce7e8"
GEMMA = "#007c70"
BGE = "#235da8"
TEACHER = "#5b6a74"
RED = "#a94e3c"
BACKGROUND = "#ffffff"

POLICIES = {
    "teacher": ("Always DeepSeek", TEACHER),
    "gemma_n9000_pure": ("Gemma n9000 pure", GEMMA),
    "gemma_n9000_gate_092": ("Gemma n9000 / 0.92", GEMMA),
    "gemma_quality": ("Gemma n1000 / 0.96", "#78908b"),
    "bge_pure": ("BGE + LR n9000 pure", BGE),
    "bge_cost": ("BGE + LR n9000 / 0.60", "#657fb4"),
    "bge_balanced": ("BGE + LR n9000 / 0.68", BGE),
}
ORDER = tuple(POLICIES)


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(name, rows):
    with (DATA / (name + ".csv")).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def canvas(title, subtitle, *, width=11.4, height=5.65):
    fig = plt.figure(figsize=(width, height), facecolor=BACKGROUND)
    fig.text(.06, .928, title, fontsize=20, fontweight="bold", color=INK, va="top")
    fig.text(.06, .855, subtitle, fontsize=10.6, color=MUTED, va="top")
    return fig


def foot(fig, note):
    fig.text(.06, .038, note, fontsize=9, color=MUTED, va="bottom")


def save(fig, name):
    fig.savefig(OUT / (name + ".svg"))
    fig.savefig(OUT / (name + ".png"), dpi=220)
    plt.close(fig)


def axis(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9eb0b5")
    ax.tick_params(length=3, color="#9eb0b5", labelcolor=MUTED, labelsize=9.5, pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=.8)


def legend(fig, handles, *, y=.132, columns=None):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.51, y), frameon=False,
               ncols=columns or len(handles), fontsize=9.2, handlelength=2.2, columnspacing=1.6)


def route_example(cost_protocol):
    cases = ("10648938", "10660131")
    predictions = {r["complaint_id"]: r for r in read_csv(TEST / "predictions.csv.gz")
                   if r["model"] == "bge" and r["rep"] == "0" and r["complaint_id"] in cases}
    routes = {r["complaint_id"]: r for r in read_csv(TEST / "routing.csv.gz")
              if r["policy_id"] == "bge_balanced" and r["complaint_id"] in cases}
    threshold = next(p["threshold"] for p in cost_protocol["policies"] if p["policy_id"] == "bge_balanced")
    examples = [{"complaint_id": cid, "confidence": predictions[cid]["confidence"], "threshold": threshold,
                 **{k: routes[cid][k] for k in ("student_label", "final_label", "reference_label", "fallback")}}
                for cid in cases]
    assert [r["fallback"] for r in examples] == ["False", "True"]
    assert all(r["final_label"] == r["reference_label"] for r in examples)
    write_csv("slide-02-routing-examples", examples)
    fig = canvas("How a complaint is routed", "BGE + LR n9000 with a 0.68 confidence threshold", height=4.85)
    ax = fig.add_axes([.06, .09, .88, .72], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    steps = (
        ("Collect", "DeepSeek labels historical\nCFPB complaints.", TEACHER),
        ("Train", "Fit the LR classifier on 9,000\nTeacher-labeled complaints.", BGE),
        ("Route", "Keep the Student label at ≥ 0.68.\nSend lower scores to DeepSeek.", GEMMA),
    )
    for x, (title, body, color) in zip((.02, .355, .69), steps, strict=True):
        ax.plot([x, x + .255], [.92, .92], color=color, lw=2)
        ax.text(x, .82, title, fontsize=16, fontweight="bold", color=INK)
        ax.text(x, .70, body, fontsize=11, va="top", linespacing=1.35, color=MUTED)
    for x in (.29, .625):
        ax.annotate("", (x + .052, .83), (x, .83), arrowprops=dict(arrowstyle="->", color="#81949a", lw=1.3))
    ax.axhline(.51, color=GRID, lw=1)
    ax.text(.02, .40, "Two held-out Test requests", color=INK, fontsize=13, fontweight="bold")
    for r, y in zip(examples, (.26, .11), strict=True):
        local = r["fallback"] == "False"
        ax.text(.02, y, f"Student predicts {r['student_label']}  ·  Confidence {float(r['confidence']):.3f}",
                color=INK, fontsize=12.3, va="center")
        ax.annotate("", (.59, y), (.49, y), arrowprops=dict(arrowstyle="->", color="#81949a", lw=1.3))
        ax.text(.62, y, f"{'Student' if local else 'DeepSeek'} returns {r['final_label']}",
                color=BGE if local else TEACHER, fontsize=12.3, fontweight="bold", va="center")
        ax.text(.62, y - .061, f"CFPB reference {r['reference_label']}", color=MUTED, fontsize=9.1, va="center")
    save(fig, "slide-02-routing")


def protocol_figure(cost_protocol, supplement):
    cohort = Counter()
    with (ROOT / "data/mortgage_complaint.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            cohort[row["split"]] += 1
    history = json.loads((ROOT / "data/lora/teacher_deepseek-v4.1-flash-1017_v3/manifest.json").read_text())
    n_test = len(cost_protocol["cases"])
    n_validation = cohort["validation"]
    assert n_validation == 1013 and cohort["history"] == history["history_cases"] and cohort["test"] == n_test
    splits = [{"split": split, "period_utc": period, "requests": n, "role": role}
              for split, period, n, role in (
                  ("History", "Jan–Sep", history["history_cases"],
                   f"{history['history_eligible_cases']:,} valid Teacher labels"),
                  ("Validation", "Oct", n_validation, "Choose models and thresholds"),
                  ("Test", "Nov–Dec", n_test, "Evaluate held-out requests"))]
    write_csv("slide-04-cohort", splits)
    original_policies = [{**p, "stage": "Original Test"} for p in cost_protocol["policies"]]
    supplemental_policies = [{**p, "stage": "Supplemental Test"} for p in supplement["policies"]]
    write_csv("slide-04-policy-selection", [{k: p[k] for k in
              ("stage", "policy_id", "model", "n_train", "threshold", "selection")}
              for p in original_policies + supplemental_policies])
    fig = canvas("Chronological evaluation protocol", "2024 CFPB mortgage complaints", height=4.65)
    ax = fig.add_axes([.06, .12, .88, .66], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x, item, color in zip((.02, .36, .70), splits, (TEACHER, BGE, GEMMA), strict=True):
        ax.plot([x, x + .265], [.88, .88], lw=2.3, color=color)
        ax.text(x, .75, item["period_utc"], fontsize=11, color=MUTED, va="top")
        ax.text(x, .61, f"{item['requests']:,}", fontsize=32, weight="bold", color=color, va="top")
        ax.text(x, .37, item["split"], fontsize=15, weight="bold", color=INK, va="top")
        ax.text(x, .23, item["role"], fontsize=10.5, color=MUTED, va="top")
    save(fig, "slide-04-protocol")


def learning_curves():
    validation = RESULT / "validation"
    gemma = json.loads((validation / "gemma3-270m-it-v3-lora-curve/analysis.json").read_text())
    bge = {int(r["n_train"]): r for r in read_csv(validation / "bge-small-en-v1.5-v3-embedding-lr/validation_metrics.csv")
           if r["n_train"]}
    teacher = float(gemma["teacher"]["accuracy"])
    rows = [{"n_train": n, "gemma_accuracy": gemma["runs"][str(n)]["strict_generation"]["accuracy"],
             "bge_accuracy": float(bge[n]["accuracy"]), "teacher_accuracy": teacher}
            for n in sorted(bge)]
    write_csv("slide-05-validation-learning-curves", rows)
    fig = canvas("Student accuracy improves as labels accumulate", "Measured on 1,013 October Validation requests")
    ax = fig.add_axes([.10, .22, .82, .56])
    for key, color, name in (("gemma_accuracy", GEMMA, "Gemma 3 LoRA"), ("bge_accuracy", BGE, "BGE + LR")):
        ax.plot([r["n_train"] for r in rows if r["n_train"] > 0],
                [100 * r[key] for r in rows if r["n_train"] > 0], color=color, marker="o", lw=2.5, ms=4.7, label=name)
    ax.axhline(100 * teacher, ls=(0, (4, 3)), color=TEACHER, lw=1.6, label=f"Always DeepSeek · {teacher:.2%}")
    axis(ax)
    ax.set_xscale("log")
    ax.set_xlim(86, 10900)
    ax.set_ylim(50, 81)
    ax.set_xticks([100, 200, 500, 1000, 2000, 5000, 9000], ["100", "200", "500", "1,000", "2,000", "5,000", "9,000"])
    ax.set_xlabel("Teacher-labeled training examples", color=INK, labelpad=6)
    ax.set_ylabel("CFPB accuracy (%)", color=INK)
    by_n = {r["n_train"]: r for r in rows}
    for n, offset in ((500, (-60, 8)), (1000, (7, -26))):
        ax.annotate(f"n{n}  ·  {by_n[n]['gemma_accuracy']:.2%}", (n, 100 * by_n[n]["gemma_accuracy"]),
                    xytext=offset, textcoords="offset points", ha="left", color=GEMMA, fontsize=9.7,
                    arrowprops=dict(arrowstyle="-", color=GEMMA, lw=.7))
    for n, key, color, offset in ((7000, "bge_accuracy", BGE, (-63, 13)), (8000, "gemma_accuracy", GEMMA, (-28, -26))):
        ax.annotate(f"{by_n[n][key]:.2%}", (n, 100 * by_n[n][key]), xytext=offset,
                    textcoords="offset points", ha="center", color=color, fontsize=9.7,
                    arrowprops=dict(arrowstyle="-", color=color, lw=.7))
    handles, _ = ax.get_legend_handles_labels()
    legend(fig, handles, y=.075)
    foot(fig, f"Separate n0 baselines   Gemma {by_n[0]['gemma_accuracy']:.2%}   ·   BGE + LR {by_n[0]['bge_accuracy']:.2%}"
              "     |     Validation Macro-F1 target 0.6633")
    save(fig, "slide-05-learning-curves")


def payback(rows):
    curves = read_csv(SUPPLEMENT / "payback_curves.csv")
    write_csv("slide-06-payback-curves", curves)
    by_policy = {key: [r for r in curves if r["policy_id"] == key] for key in ORDER}
    fig = canvas("How many online requests to break even?", "Cumulative compute savings relative to Always DeepSeek")
    ax = fig.add_axes([.095, .24, .56, .53])
    zoom = fig.add_axes([.745, .24, .195, .53])
    for panel in (ax, zoom):
        axis(panel)
        panel.axhline(0, color=TEACHER, lw=1, zorder=2)
    for key in ORDER[1:]:
        _, color = POLICIES[key]
        curve = by_policy[key]
        line = "--" if key.endswith("pure") else "-"
        ax.plot([int(r["future_requests"]) for r in curve], [float(r["net_compute_saving_usd"]) for r in curve],
                color=color, lw=2, ls=line)
        k = int(rows[key]["break_even_requests"])
        saving_at_k = next(float(r["net_compute_saving_usd"]) for r in curve if int(r["future_requests"]) == k)
        if key.startswith("bge"):
            zoom.plot([int(r["future_requests"]) for r in curve], [float(r["net_compute_saving_usd"]) for r in curve],
                      color=color, lw=2, ls=line)
            zoom.scatter(k, saving_at_k, c=color, s=12, zorder=4)
        else:
            ax.scatter(k, saving_at_k, c=color, s=25, zorder=4)
            dx, dy = {"gemma_n9000_pure": (-8, 15), "gemma_quality": (0, -26),
                      "gemma_n9000_gate_092": (0, 15)}[key]
            ax.annotate(f"{k:,}", (k, saving_at_k), xytext=(dx, dy), textcoords="offset points", ha="center",
                        color=color, fontsize=9, weight="bold",
                        bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.axvline(5000, color="#bacbcd", lw=1, ls=":")
    ax.axvline(10000, color="#bacbcd", lw=1, ls=":")
    ax.set_xlim(0, 10200)
    ax.set_ylim(-.67, 1.65)
    ax.set_xticks([0, 2500, 5000, 7500, 10000], ["0", "2,500", "5,000", "7,500", "10,000"])
    ax.set_xlabel("Online requests after Student is ready", color=INK, labelpad=6)
    ax.set_ylabel("Cumulative savings (USD)", color=INK)
    zoom.set_xlim(0, 50)
    zoom.set_ylim(-.0035, .0052)
    zoom.set_xticks([0, 25, 50])
    zoom.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}"))
    zoom.set_title("BGE + LR · first 50 requests", fontsize=10.1, color=INK, pad=8)
    zoom.set_xlabel("Online requests", color=INK, labelpad=6)
    zoom.text(.92, .10, "20 pure\n23 gate 0.60\n25 gate 0.68", transform=zoom.transAxes,
              fontsize=8.7, color=BGE, ha="right", va="bottom", linespacing=1.25,
              bbox=dict(facecolor="white", edgecolor="none", pad=2))
    handles = [Line2D([0], [0], color=POLICIES[key][1], ls="--" if key.endswith("pure") else "-",
                      label=POLICIES[key][0]) for key in ORDER[1:]]
    legend(fig, handles, y=.075, columns=3)
    foot(fig, "Modeled compute savings from held-out Test measurements. Each curve includes fixed deployment cost.")
    save(fig, "slide-06-payback")


def total_cost(rows):
    items = []
    for key in ORDER:
        r = rows[key]
        for horizon in (5000, 10000):
            fixed = float(r["fixed_cost_usd"])
            student = horizon * float(r["student_unit_cost_usd"])
            fallback = horizon * float(r["fallback_unit_cost_usd"])
            total = float(r[f"cost_{horizon}_usd"])
            assert np.isclose(fixed + student + fallback, total, atol=1e-12)
            items.append({"policy_id": key, "configuration": POLICIES[key][0], "requests": horizon, "fixed_usd": fixed,
                          "student_usd": student, "teacher_usd": fallback, "total_usd": total,
                          "test_accuracy": r["test_accuracy"], "teacher_call_rate": r["fallback_rate"]})
    write_csv("slide-07-cost-components", items)
    fig = canvas("Compute cost at two request volumes", "Fixed deployment, Student service and Teacher calls")
    positions = {k: i for i, k in enumerate(ORDER)}
    for left, horizon in ((.222, 5000), (.535, 10000)):
        ax = fig.add_axes([left, .23, .288, .52])
        axis(ax, "x")
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_xlim(0, 1.76)
        ax.set_ylim(len(ORDER) - .47, -.53)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_xticks([0, .5, 1, 1.5], ["$0", "$0.5", "$1.0", "$1.5"])
        ax.set_yticks(range(len(ORDER)), [POLICIES[k][0] if horizon == 5000 else "" for k in ORDER])
        ax.set_title(f"{horizon:,} future requests", loc="left", fontsize=12.2, color=INK, pad=8)
        for r in (r for r in items if r["requests"] == horizon):
            x, y = 0., positions[r["policy_id"]]
            for key, color in (("fixed_usd", "#b8c7c9"), ("student_usd", "#387fb0"), ("teacher_usd", TEACHER)):
                ax.barh(y, r[key], left=x, color=color, height=.57)
                x += r[key]
            ax.text(x + .023, y, f"${r['total_usd']:.3f}", fontsize=8.8, color=INK, va="center")
    stats = fig.add_axes([.838, .23, .142, .52], xlim=(0, 1), ylim=(len(ORDER) - .47, -.53))
    stats.axis("off")
    for x, title in ((.22, "Accuracy"), (.74, "Teacher calls")):
        stats.text(x, -.66, title, fontsize=9, fontweight="bold", color=INK, ha="center")
    for key, y in positions.items():
        stats.text(.22, y, f"{float(rows[key]['test_accuracy']):.2%}", fontsize=9, ha="center", va="center", color=INK)
        stats.text(.74, y, f"{float(rows[key]['fallback_rate']):.2%}", fontsize=9, ha="center", va="center", color=INK)
    handles = [Line2D([0], [0], lw=6, color=color, label=name) for color, name in
               (("#b8c7c9", "Fixed deployment"), ("#387fb0", "Student service"), (TEACHER, "Teacher calls"))]
    legend(fig, handles, y=.092)
    foot(fig, "Quality is measured on 2,024 Test requests. Total costs are modeled from Test timing and token usage.")
    save(fig, "slide-07-total-cost")


def frontier(rows):
    coords = {key: (float(rows[key]["cost_10000_usd"]), 100 * float(rows[key]["test_accuracy"])) for key in ORDER}
    efficient = []
    best_accuracy = float("-inf")
    for cost, accuracy in sorted(coords.values(), key=lambda point: (point[0], -point[1])):
        if accuracy > best_accuracy:
            efficient.append((cost, accuracy))
            best_accuracy = accuracy
    write_csv("slide-08-cost-accuracy", [{"policy_id": k, "configuration": POLICIES[k][0],
               "cost_10000_usd": x, "test_accuracy_percent": y} for k, (x, y) in coords.items()])
    fig = canvas("Test accuracy vs. cost at 10,000 requests", "Solid gray shows the Pareto frontier. Colored arrows show the effect of fallback.")
    ax = fig.add_axes([.105, .19, .805, .57])
    axis(ax, "both")
    ax.set_xlim(-.035, 1.67)
    ax.set_ylim(74.25, 80.12)
    ax.set_xticks([0, .25, .50, .75, 1, 1.25, 1.50], ["$0", "$0.25", "$0.50", "$0.75", "$1", "$1.25", "$1.50"])
    ax.set_xlabel("Modeled total cost for 10,000 online requests (USD)", color=INK, labelpad=8)
    ax.set_ylabel("CFPB Test accuracy (%)", color=INK)
    for start, end, color in (("gemma_n9000_pure", "gemma_n9000_gate_092", GEMMA), ("bge_pure", "bge_balanced", BGE)):
        ax.annotate("", coords[end], coords[start], arrowprops=dict(arrowstyle="->", color=color,
                    lw=1.4, linestyle="--", alpha=.75, shrinkA=8, shrinkB=10), zorder=3)
    ax.plot(*zip(*efficient), color="#68757b", lw=1.8, label="Pareto frontier", zorder=4)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=MUTED)
    label_specs = {
        "teacher": ("Always DeepSeek", (1.64, 78.92), "right"),
        "gemma_n9000_pure": ("Gemma n9000 pure", (.70, 74.65), "right"),
        "gemma_n9000_gate_092": ("Gemma n9000 / 0.92", (1.35, 79.82), "right"),
        "gemma_quality": ("Gemma n1000 / 0.96", (1.53, 80.00), "center"),
        "bge_pure": ("BGE n9000 pure", (.075, 75.67), "left"),
        "bge_cost": ("BGE n9000 / 0.60", (.03, 78.53), "left"),
        "bge_balanced": ("BGE n9000 / 0.68", (.39, 79.43), "left"),
    }
    for key, (x, y) in coords.items():
        _, color = POLICIES[key]
        label, pos, align = label_specs[key]
        extra = key in ("gemma_quality", "bge_cost")
        is_pure = key.endswith("pure")
        marker = "D" if key == "teacher" else "s" if key.startswith("bge") else "o"
        full_label = label + "\n" + f"{y:.2f}%  ·  ${x:.3f}"
        if extra:
            full_label = label
        label_size = 8.6 if extra else 9.8
        ax.scatter(x, y, s=52 if extra else 69, marker=marker, linewidth=1.6, zorder=5,
                   facecolors="white" if is_pure else color, edgecolors=color)
        ax.annotate(full_label, (x, y), xytext=pos, color=color, fontsize=label_size, ha=align, va="center",
                    fontweight="normal" if extra else "semibold", linespacing=1.25,
                    arrowprops=dict(arrowstyle="-", lw=.75, color=color, shrinkA=4, shrinkB=6), zorder=6)
    foot(fig, "2,024 held-out Test requests. Open markers are pure, filled markers are gated, and the diamond is Teacher.")
    save(fig, "slide-08-cost-accuracy")


def fallback_waterfalls(rows):
    comparisons = (("gemma_n9000_pure", "gemma_n9000_gate_092", "Gemma 3 n9000  ·  0.92 gate", GEMMA),
                   ("bge_pure", "bge_balanced", "BGE + LR n9000  ·  0.68 gate", BGE))
    fig = canvas("How fallback changes classification outcomes", "Changes relative to each pure Student on the same 2,024 Test requests")
    entries = []
    for left, (pure, gated, name, color) in zip((.116, .57), comparisons, strict=True):
        p, r = rows[pure], rows[gated]
        recovered, lost = int(r["corrected_by_fallback"]), int(r["introduced_by_fallback"])
        delta = recovered - lost
        assert int(r["correct"]) - int(p["correct"]) == delta
        entries.append({"configuration": name, "pure_correct": p["correct"], "gated_correct": r["correct"],
                        "pure_test_accuracy": p["test_accuracy"], "gated_test_accuracy": r["test_accuracy"],
                        "teacher_calls": r["teacher_calls"], "teacher_call_rate": r["fallback_rate"],
                        "recovered": recovered, "new_errors": lost, "net_extra_correct": delta})
        ax = fig.add_axes([left, .25, .35, .46])
        axis(ax)
        ax.set_title(name, color=color, loc="left", fontsize=12.5, fontweight="bold", pad=9)
        ax.set_xlim(-.55, 2.55)
        ax.set_ylim(0, 173)
        ax.set_xticks([0, 1, 2], ["Errors fixed", "New errors", "Net gain"])
        ax.set_yticks([0, 50, 100, 150])
        if left < .2:
            ax.set_ylabel("Test requests", color=INK)
        ax.bar([0, 1, 2], [recovered, lost, delta], bottom=[0, delta, 0],
               color=["#47a08e", RED, color], width=.57, zorder=3)
        for x, y in ((.285, recovered), (1.285, delta)):
            ax.plot([x, x + .43], [y, y], color="#8f9fa5", lw=1, ls=":")
        ax.text(0, recovered + 5, f"+{recovered}", ha="center", color=GEMMA, fontsize=11, fontweight="bold")
        ax.text(1, delta + lost/2, f"−{lost}", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
        ax.text(2, delta + 5, f"+{delta}", ha="center", color=color, fontsize=11, fontweight="bold")
        ax.text(0, -.24, f"Accuracy  {float(p['test_accuracy']):.2%} → {float(r['test_accuracy']):.2%}\n"
                f"Teacher calls  {int(r['teacher_calls']):,}  ({float(r['fallback_rate']):.2%})",
                transform=ax.transAxes, va="top", ha="left", fontsize=9.5, color=MUTED, linespacing=1.35)
    write_csv("slide-09-fallback-corrections", entries)
    save(fig, "slide-09-fallback-corrections")


def cost_model(protocol):
    c = protocol["cost"]
    write_csv("slide-11-assumptions", [c])
    fig = canvas("How we price compute savings and errors", "Original Test pricing and utilization assumptions", height=4.9)
    fig.text(.07, .702, "TOTAL COMPUTE COST", fontsize=10.4, color=GEMMA, weight="bold")
    fig.text(.07, .58, r"$C(H) = F + H\, (\bar{c}_{\mathrm{student}} + \bar{c}_{\mathrm{fallback}})$", fontsize=21, color=INK)
    fig.text(.07, .49, "Fixed deployment cost plus Student service and Teacher fallback over H requests.", fontsize=11, color=MUTED)
    fig.add_artist(Line2D([.07, .93], [.43, .43], transform=fig.transFigure, lw=1, color=GRID))
    fig.text(.07, .35, "NET BENEFIT VS. ALWAYS DEEPSEEK", fontsize=10.4, color=GEMMA, weight="bold")
    fig.text(.07, .23, r"$B(H,\lambda) = C_{\mathrm{teacher}}(H) - C(H) - \lambda\, (E_{\mathrm{policy}} - E_{\mathrm{teacher}})$",
             fontsize=20, color=INK)
    fig.text(.07, .142, "Compute savings minus the cost of additional classification errors.", fontsize=11, color=MUTED)
    foot(fig, (f"USD {c['gpu_hourly_usd']:.2f}/GPU-hour   ·   USD {c['teacher_input_per_million']:.2f}/M input tokens   ·   "
               f"USD {c['teacher_output_per_million']:.2f}/M output tokens   ·   No cache discount   ·   {c['utilization']:.0%} GPU utilization"))
    save(fig, "slide-11-cost-model")


def error_loss():
    ids = ("bge_pure", "bge_cost", "bge_balanced", "gemma_n9000_gate_092")
    records = [r for r in read_csv(SUPPLEMENT / "net_benefit.csv") if r["policy_id"] in (*ids, "teacher")
               and int(r["horizon"]) in (5000, 10000)]
    write_csv("slide-12-error-loss", records)
    lookup = {(r["policy_id"], int(r["horizon"])): r for r in records if float(r["error_cost_usd"]) == 0}
    styles = {ids[0]: (BGE, "--"), ids[1]: ("#597eb3", "-."), ids[2]: (BGE, "-"), ids[3]: (GEMMA, "-")}
    fig = canvas("When classification errors carry a cost", "Modeled net benefit relative to Always DeepSeek")
    x = np.linspace(0, .01, 151)
    for left, horizon in ((.105, 5000), (.555, 10000)):
        ax = fig.add_axes([left, .24, .37, .53])
        axis(ax)
        ax.set_xlim(0, .01)
        ax.set_ylim(-1.95, 1.7)
        ax.set_xticks([0, .0025, .005, .0075, .01], ["$0", "$0.0025", "$0.005", "$0.0075", "$0.01"])
        ax.set_yticks([-1.5, -1, -.5, 0, .5, 1, 1.5])
        ax.axhline(0, color=TEACHER, lw=1.05, zorder=2)
        for policy, (color, linestyle) in styles.items():
            row = lookup[policy, horizon]
            net = float(row["compute_savings_usd"]) - x * float(row["extra_errors_vs_teacher"])
            ax.plot(x, net, color=color, ls=linestyle, lw=2.15)
        ax.set_xlabel("Assumed loss per classification error (USD)", color=INK, labelpad=8)
        if left < .2:
            ax.set_ylabel("Net benefit (USD)", color=INK)
        ax.set_title(f"{horizon:,} future requests", color=INK, fontsize=12.4, weight="bold", loc="left", pad=7)
    handles = [Line2D([0], [0], color=color, ls=linestyle, label=POLICIES[key][0])
               for key, (color, linestyle) in styles.items()]
    legend(fig, handles, y=.102)
    foot(fig, "The gray zero line is Always DeepSeek. Each policy uses its measured Test error rate and modeled online cost.")
    save(fig, "slide-12-error-loss")


def editable_tables(rows):
    validation = ROOT / "output/lora/gemma3-270m-it_v3_n9000/training.json"
    gemma = json.loads(validation.read_text())
    bge = json.loads((RESULT / "validation/bge-small-en-v1.5-v3-embedding-lr/models/n9000.json").read_text())
    dimension = len(bge["coef"][0])
    write_csv("slide-03-models", [
        {"role": "Teacher", "model": "DeepSeek V4.1 Flash 1017", "trainable_parameters": "", "setup": "Archived Teacher labels"},
        {"role": "Student", "model": "Gemma 3 270M IT LoRA", "trainable_parameters": gemma["trainable_parameters"],
         "setup": f"Rank 8, alpha 16, learning rate {gemma['learning_rate']}, {gemma['epochs']} epochs"},
        {"role": "Student", "model": "BGE-small-en-v1.5 + LR", "trainable_parameters": len(bge["coef"]) * dimension + len(bge["intercept"]),
         "setup": f"Frozen {dimension}-dimensional encoder, five-class logistic regression"},
    ])
    write_csv("slide-03-cfpb-labels", [{"label": label, "class": name} for label, name in (
        ("A", "Mortgage application or refinancing"), ("B", "Closing or settlement"), ("C", "Loan servicing and account management"),
        ("D", "Payment difficulty, default or relief"), ("E", "Credit reporting and related services"))])
    variant_names = {
        "gemma3-270m-it_v3_n9000": "Original n9000",
        "gemma3-270m-it_v3_n9000_r8_a16_lr1e-4_e3_drop0.05": "n9000 · rank 8 · alpha 16 · LR 1e-4",
        "gemma3-270m-it_v3_n9000_r32_a64_lr5e-5_e3_drop0.05": "n9000 · rank 32 · alpha 64 · LR 5e-5",
        "gemma3-270m-it_v3_n1000": "Original n1000",
    }
    variants = {r["configuration"]: r for r in read_csv(RESULT / "test-expanded/metrics.csv")}
    write_csv("slide-10-gemma-configurations", [{"configuration": label, **{k: variants[key][k] for k in
               ("n_test", "test_accuracy", "test_agreement", "test_macro_f1", "test_correct")}}
              for key, label in variant_names.items()])
    conclusion = ("gemma_n9000_pure", "gemma_n9000_gate_092", "gemma_quality", "bge_balanced", "bge_pure", "teacher")
    write_csv("slide-13-final-comparison", [{"configuration": POLICIES[key][0], **{k: rows[key][k] for k in
               ("test_accuracy", "teacher_agreement", "break_even_requests", "online_cost_percent_of_teacher")}} for key in conclusion])


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelsize": 10.5, "text.color": INK,
                         "svg.fonttype": "path", "svg.hashsalt": "llm-jit-13-slide", "savefig.facecolor": BACKGROUND})
    DATA.mkdir(parents=True, exist_ok=True)
    original = json.loads((TEST / "protocol.json").read_text())
    supplement = json.loads((SUPPLEMENT / "protocol.json").read_text())
    rows = {r["policy_id"]: r for r in read_csv(SUPPLEMENT / "comparison.csv")}
    assert set(rows) == set(ORDER) and len(original["cases"]) == 2024
    route_example(original)
    protocol_figure(original, supplement)
    learning_curves()
    payback(rows)
    total_cost(rows)
    frontier(rows)
    fallback_waterfalls(rows)
    cost_model(supplement)
    error_loss()
    editable_tables(rows)


if __name__ == "__main__":
    main()
