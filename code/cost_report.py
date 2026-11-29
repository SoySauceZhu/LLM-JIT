"""Figures and Chinese report for the reproducible phase-two cost analysis."""

import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
import numpy as np

COLORS = {"bge": "#245db3", "gemma": "#008779", "teacher": "#65717b"}
NAMES = {"bge": "Embedding + LR", "gemma": "Gemma3 LoRA", "teacher": "Always Teacher"}


def name(p):
    if p["model"] == "teacher":
        return "Always Teacher"
    return f'{NAMES[p["model"]]} n={p["n_train"]}' + (f' / gate {p["threshold"]:.3g}' if p["threshold"] else " / no gate")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def frontier(policies, metric):
    best = -np.inf
    result = []
    for p in sorted(policies, key=lambda r: (r["total_cost_usd"], -r[metric])):
        if p[metric] > best + 1e-12:
            best = p[metric]
            result.append(p)
    return result


def render(out, cfg, policies, training, envelopes):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": .18, "axes.axisbelow": True, "savefig.facecolor": "white",
        "figure.facecolor": "white", "pdf.fonttype": 42})
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    lookup = {p["policy_id"]: p for p in policies}
    teacher = policies[0]
    selected = [lookup[r["policy_id"]] for r in read_csv(out / "selected_policies.csv")]
    pure = [p for p in policies if p["threshold"] == 0]
    best_gate = []
    for model in ("gemma", "bge"):
        for n in sorted({p["n_train"] for p in pure}):
            options = [p for p in policies if p["model"] == model and p["n_train"] == n
                       and p["threshold"] and p["macro_f1"] >= cfg["min_macro_f1"]]
            if options:
                best_gate.append(min(options, key=lambda p: p["total_cost_usd"]))
    foot = (f'Projection: {cfg["horizon"]:,} future requests; evaluation: 1,013 cases. '
            f'GPU scenario ${cfg["gpu_hourly_usd"]:.2f}/h, utilization {cfg["utilization"]:.0%}, cache {cfg["cache_fraction"]:.0%}.')

    def save(fig, filename, subtitle=None):
        fig.text(.02, .012, subtitle or foot, fontsize=8, color="#4e5963")
        fig.tight_layout(rect=(0, .045, 1, .96))
        fig.savefig(figs / f"{filename}.png", dpi=180)
        fig.savefig(figs / f"{filename}.pdf")
        plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for family in ("gemma", "bge"):
        group = [t for t in training if t["model"] == family]
        n = [t["n_train"] for t in group]
        axs[0].plot(n, [t["training_seconds"] for t in group], "o-", color=COLORS[family], label=NAMES[family])
        axs[1].plot(n, [t["fixed_cost_no_gate_usd"] for t in group], "o-", color=COLORS[family], label=NAMES[family])
        axs[1].plot(n, [t["fixed_cost_gate_usd"] for t in group], "--", color=COLORS[family], alpha=.7)
    axs[0].set(yscale="symlog", ylabel="Core training seconds (symlog)", xlabel="Teacher labels used for training")
    axs[1].set(ylabel="One-time modeled cost (USD)", xlabel="Teacher labels used for training")
    axs[0].legend()
    axs[1].legend(title="Solid: no gate; dashed: gate")
    fig.suptitle("Training time and one-time deployment investment", fontsize=16)
    save(fig, "01_training_cost")

    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    xs = np.linspace(0, cfg["horizon"], 101)
    for col, family in enumerate(("gemma", "bge")):
        for row, source in enumerate((pure, best_gate)):
            ax = axs[row, col]
            group = sorted([p for p in source if p["model"] == family], key=lambda p: p["n_train"])
            palette = plt.cm.viridis(np.linspace(.05, .92, len(group)))
            for p, color in zip(group, palette):
                ax.plot(xs, xs * p["marginal_saving_usd"] - p["fixed_cost_usd"], color=color,
                        label=f'n={p["n_train"]}' + (f', t={p["threshold"]:.3g}' if row else ""))
                be = p["break_even_requests"]
                if be is not None and be <= cfg["horizon"]:
                    ax.scatter([be], [0], s=16, color=color)
            ax.axhline(0, color="#27333c", lw=1)
            ax.set(title=NAMES[family] + (" / no gate" if row == 0 else " / cheapest gate with F1 >= 0.6633"),
                   xlabel="Requests after Student is ready", ylabel="Net savings versus Teacher (USD)")
            ax.legend(fontsize=7, ncol=2, loc="lower right")
            if family == "bge" and row == 0:
                inset = ax.inset_axes([.08, .52, .44, .40])
                early = np.linspace(0, 40, 81)
                for p, color in zip(group, palette):
                    inset.plot(early, early * p["marginal_saving_usd"] - p["fixed_cost_usd"], color=color, lw=1)
                inset.axhline(0, color="#27333c", lw=.7)
                inset.set_title("First 40 requests", fontsize=8)
                inset.tick_params(labelsize=7)
    fig.suptitle("When does each Student recover its investment?", fontsize=16)
    save(fig, "02_payback")

    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
    for family, ax in zip(("gemma", "bge"), axs):
        for n, color in zip((1000, 2000, 9000), ("#d55247", "#078779", "#6f59a4")):
            p = next(p for p in pure if p["model"] == family and p["n_train"] == n)
            m = next(t for t in training if t["model"] == family and t["n_train"] == n)
            start = m["trigger_sequence_no"]
            ax.plot([0, start, start], [0, 0, -p["fixed_cost_usd"]], color=color, alpha=.65)
            ax.plot(start + xs, xs * p["marginal_saving_usd"] - p["fixed_cost_usd"], color=color,
                    label=f'n={n}; accuracy={p["accuracy"]:.1%}')
            ax.scatter([start + cfg["horizon"]], [p["savings_usd"]], color=color, marker="s", s=30)
            be = p["break_even_requests"]
            if be is not None and be <= cfg["horizon"]:
                ax.scatter([start + be], [0], color=color, s=25)
                ax.annotate(f"break-even {start + be:,}", (start + be, 0),
                            xytext=(-100 if n == 9000 else 3, 14 if n != 2000 else 30),
                            textcoords="offset points", fontsize=8)
        ax.axhline(0, color="#27333c", lw=1)
        ax.set(title=NAMES[family], xlabel="Historical trigger + future request offset (schematic)", ylabel="Net savings versus Teacher (USD)")
        ax.legend(fontsize=8)
    fig.suptitle("Training timing and payback", fontsize=16)
    save(fig, "03_training_timing", "Schematic: investment charged at trigger; training delay is not modeled. Squares mark each policy's OWN 5,000-request endpoint.")

    highlight = [min([p for p in policies if p["model"] == f and p["macro_f1"] >= cfg["min_macro_f1"]],
                     key=lambda p: p["total_cost_usd"]) for f in ("bge", "gemma")]
    highlight += [lookup[r["policy_id"]] for r in envelopes["macro_f1_constrained"][-2:]]
    highlight = list({p["policy_id"]: p for p in highlight}.values())
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax in axs:
        for family, marker in (("bge", "s"), ("gemma", "o")):
            all_gates = [p for p in policies if p["model"] == family and p["threshold"]]
            ax.scatter([p["total_cost_usd"] for p in all_gates], [100 * p["accuracy"] for p in all_gates],
                       s=8, alpha=.12, color=COLORS[family], marker=marker, rasterized=True)
            for source, fill in ((pure, False), (highlight, True)):
                group = [p for p in source if p["model"] == family]
                ax.scatter([p["total_cost_usd"] for p in group], [100 * p["accuracy"] for p in group],
                           s=45, facecolors=COLORS[family] if fill else "white", edgecolors=COLORS[family], marker=marker, zorder=3)
        front = frontier(policies, "accuracy")
        ax.plot([p["total_cost_usd"] for p in front], [100 * p["accuracy"] for p in front], color="#8d9994", lw=1.5, zorder=2)
        ax.scatter([teacher["total_cost_usd"]], [100 * teacher["accuracy"]], color=COLORS["teacher"], marker="D", s=65, zorder=4)
        ax.set(xlabel="Total modeled cost for future requests (USD)", ylabel="Accuracy versus CFPB reference (%)")
    axs[0].set_title("All measured policies")
    axs[1].set(title="Selected cost and quality tradeoffs", ylim=(73, 80.2), xlim=(-.015, 1.02))
    placements = [(0.04, 76.4), (.37, 76.5), (.20, 79.5), (.65, 79.7)]
    for p, pos in zip(highlight, placements):
        axs[1].annotate(f'{"LR" if p["model"] == "bge" else "Gemma"} n{p["n_train"]}\nt={p["threshold"]:.3g}',
            (p["total_cost_usd"], 100 * p["accuracy"]), xytext=pos, fontsize=8, color=COLORS[p["model"]],
            arrowprops={"arrowstyle": "-", "color": COLORS[p["model"]], "lw": .8},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 2})
    axs[1].annotate("Always Teacher", (teacher["total_cost_usd"], teacher["accuracy"] * 100),
                    xytext=(.80, 78.0), fontsize=8, arrowprops={"arrowstyle": "-", "color": COLORS["teacher"]})
    handles = [Line2D([], [], color=COLORS[f], marker=m, linestyle="", label=NAMES[f]) for f, m in (("bge", "s"), ("gemma", "o"), ("teacher", "D"))]
    axs[0].legend(handles=handles, loc="lower right", fontsize=8)
    fig.suptitle(f'Cost and accuracy at {cfg["horizon"]:,} future requests', fontsize=16)
    save(fig, "04_cost_accuracy", foot + " Hollow: no gate. Large filled: selected gates. Faint: full threshold scan.")

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(axs, ("macro_f1", "agreement"), ("Macro-F1", "Teacher agreement")):
        for family, marker in (("bge", "s"), ("gemma", "o")):
            group = [p for p in policies if p["model"] == family]
            ax.scatter([p["total_cost_usd"] for p in group], [p[metric] for p in group], s=10, alpha=.2, color=COLORS[family], marker=marker, label=NAMES[family])
        f = frontier(policies, metric)
        ax.plot([p["total_cost_usd"] for p in f], [p[metric] for p in f], color="#7c8783")
        ax.scatter([teacher["total_cost_usd"]], [teacher[metric]], color=COLORS["teacher"], marker="D", s=60)
        ax.set(xlabel="Total modeled cost (USD)", ylabel=title)
    axs[0].axhline(cfg["min_macro_f1"], color="#ad5c42", ls="--", label="F1 requirement 0.6633")
    axs[0].legend(fontsize=8)
    fig.suptitle("Cost versus class balance and Teacher agreement", fontsize=16)
    save(fig, "05_cost_quality")

    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for row, family in enumerate(("gemma", "bge")):
        for n, color in zip((1000, 5000, 7000, 9000), plt.cm.viridis(np.linspace(.05, .9, 4))):
            group = [p for p in policies if p["model"] == family and p["n_train"] == n]
            for col, metric in enumerate(("error_rate", "total_cost_usd", "fallback_rate")):
                axs[row, col].plot([p["threshold"] for p in group], [p[metric] * (100 if col != 1 else 1) for p in group], color=color, label=f"n={n}")
        axs[row, 0].axhline(teacher["error_rate"] * 100, color=COLORS["teacher"], ls="--", label="Teacher")
        axs[row, 1].axhline(teacher["total_cost_usd"], color=COLORS["teacher"], ls="--")
        for col, label in enumerate(("Final classification error (%)", "Total cost (USD)", "Teacher fallback (%)")):
            axs[row, col].set(xlabel="Confidence threshold", ylabel=label, title=NAMES[family])
        axs[row, 0].legend(fontsize=8)
    fig.suptitle("Higher thresholds increase fallback; accuracy need not improve monotonically", fontsize=15)
    save(fig, "06_threshold_tradeoff")

    best_ids = list(dict.fromkeys(["teacher", *(p["policy_id"] for p in highlight),
        *(r["policy_id"] for r in envelopes["macro_f1_constrained"]),
        *(max([p for p in pure if p["model"] == f], key=lambda p: p["accuracy"])["policy_id"] for f in ("gemma", "bge"))]))
    comparison = [lookup[i] for i in best_ids]
    fig, ax = plt.subplots(figsize=(13, max(5, .65 * len(comparison))))
    left = np.zeros(len(comparison))
    for field, label, color in (("fixed_cost_usd", "One-time investment", "#d9a15f"), ("student_future_cost_usd", "Student inference", "#3274a1"), ("teacher_future_cost_usd", "Teacher API", "#8b969a")):
        v = np.array([p[field] for p in comparison])
        ax.barh(range(len(comparison)), v, left=left, color=color, label=label)
        left += v
    for i, p in enumerate(comparison):
        ax.text(p["total_cost_usd"] + .01, i, f'{p["savings_percent"]:.1f}% saved | acc {p["accuracy"]:.1%}', va="center", fontsize=8)
    ax.set(yticks=range(len(comparison)), yticklabels=[name(p) for p in comparison], xlabel="Total cost (USD)")
    ax.set_xlim(0, max(p["total_cost_usd"] for p in comparison) * 1.5)
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Where the money goes", fontsize=16)
    save(fig, "07_cost_components")

    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
    losses = np.logspace(-6, 2, 240)
    for ax, constraint in zip(axs, ("unconstrained", "macro_f1_constrained")):
        for p in comparison:
            if constraint == "macro_f1_constrained" and p["macro_f1"] < cfg["min_macro_f1"]:
                continue
            benefit = p["savings_usd"] + losses * cfg["horizon"] * (p["accuracy"] - teacher["accuracy"])
            ax.plot(losses, benefit, label=name(p), alpha=.65, lw=1)
        eligible = [p for p in policies if constraint == "unconstrained" or p["macro_f1"] >= cfg["min_macro_f1"]]
        upper = np.max([p["savings_usd"] + losses * cfg["horizon"] * (p["accuracy"] - teacher["accuracy"]) for p in eligible], axis=0)
        ax.plot(losses, upper, color="#142d38", lw=2.5, label="Best measured net benefit")
        ax.axhline(0, color="#65717b", lw=1)
        ax.set(xscale="log", yscale="symlog", ylim=(-3, max(3, upper.max() * 1.3)),
               xlabel="Assumed loss per classification error (USD)", ylabel="Net benefit versus Teacher (USD, symlog)",
               title="Unconstrained" if constraint == "unconstrained" else "Macro-F1 >= 0.6633")
    axs[0].legend(fontsize=6.5, loc="upper left")
    axs[1].legend(fontsize=6.5, loc="upper left")
    fig.suptitle("When do classification errors outweigh compute savings?", fontsize=16)
    save(fig, "08_error_loss_benefit")

    sensitivity = read_csv(out / "sensitivity.csv")
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))
    prices = [.05, .1, .25, .5, 1, 2, 4]
    loss_values = [0., 1e-5, 1e-4, .001, .01, .1, 1, 10, 100]
    for ax, constraint in zip(axs, ("none", "macro_f1")):
        matrix = np.zeros((len(prices), len(loss_values)))
        for i, price in enumerate(prices):
            for j, loss in enumerate(loss_values):
                r = next(r for r in sensitivity if float(r["gpu_hourly_usd"]) == price and r["constraint"] == constraint
                         and float(r["utilization"]) == 1 and float(r["cache_fraction"]) == 0
                         and np.isclose(float(r["error_loss_usd"]), loss, atol=1e-12, rtol=1e-6))
                matrix[i, j] = {"teacher": 0, "bge": 1, "gemma": 2}[r["model"]]
                txt = "Teacher" if r["model"] == "teacher" else f'n{r["n_train"]}\nt={float(r["threshold"]):.2g}'
                ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white")
        ax.imshow(matrix, cmap=ListedColormap([COLORS["teacher"], COLORS["bge"], COLORS["gemma"]]), vmin=0, vmax=2, aspect="auto")
        ax.set(xticks=range(len(loss_values)), xticklabels=[f"{v:g}" for v in loss_values], yticks=range(len(prices)), yticklabels=prices,
               xlabel="Loss per classification error (USD)", ylabel="GPU instance price (USD/hour)",
               title="Unconstrained" if constraint == "none" else "Macro-F1 >= 0.6633")
        ax.grid(False)
    fig.suptitle("Best measured strategy across price and error-loss assumptions", fontsize=16)
    save(fig, "09_optimal_strategy", "Blue: Embedding + LR; green: Gemma3; gray: Teacher. Retrospective choices; 100% utilization, no Teacher input cache.")

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, field, values in ((axs[0], "utilization", [.1, .25, .5, 1]), (axs[1], "cache_fraction", [0, .5, .9])):
        for loss, color in zip((0, .001, .01), ("#245db3", "#008779", "#ab6358")):
            group = []
            for value in values:
                r = next(r for r in sensitivity if float(r["gpu_hourly_usd"]) == .5 and r["constraint"] == "macro_f1"
                         and np.isclose(float(r["error_loss_usd"]), loss, atol=1e-12)
                         and float(r[field]) == value
                         and float(r["cache_fraction" if field == "utilization" else "utilization"]) == (0 if field == "utilization" else 1))
                group.append(float(r["net_benefit_usd"]))
            ax.plot(np.array(values) * 100, group, "o-", color=color, label=f"error loss ${loss:g}")
        ax.set(xlabel="GPU serving utilization (%)" if field == "utilization" else "Teacher input tokens cached (%)",
               ylabel="Best net benefit with F1 >= 0.6633 (USD)")
        ax.legend(fontsize=8)
    fig.suptitle("Idle GPU time and cheaper Teacher tokens reduce the benefit", fontsize=16)
    save(fig, "10_utilization_cache", "Sensitivity at assumed GPU price $0.50/hour; one factor changes at a time. Uniform cache fraction is a scenario, not measured cache usage.")
    write_report(out, cfg, policies, training, envelopes, best_gate)


def write_report(out, cfg, policies, training, envelopes, best_gate):
    lookup = {p["policy_id"]: p for p in policies}
    teacher = policies[0]
    pure = [p for p in policies if p["threshold"] == 0]
    cheapest = min(policies, key=lambda p: p["total_cost_usd"])
    constrained = min([p for p in policies if p["macro_f1"] >= cfg["min_macro_f1"]], key=lambda p: p["total_cost_usd"])
    teacher_quality = min([p for p in policies if p["accuracy"] >= teacher["accuracy"] and p["macro_f1"] >= cfg["min_macro_f1"]], key=lambda p: p["total_cost_usd"])
    evidence = json.loads((out / "evidence_summary.json").read_text())
    benchmark_summary = Path(__file__).resolve().parents[1] / cfg["benchmark_directory"] / "summary.json"
    bench = json.loads(benchmark_summary.read_text())
    benchmark_link = os.path.relpath(benchmark_summary, out)
    fmt = lambda p: f'{name(p)}：总成本 ${p["total_cost_usd"]:.4f}，节省 {p["savings_percent"]:.2f}%，Accuracy {p["accuracy"]:.2%}，Macro-F1 {p["macro_f1"]:.4f}'
    lines = ["# 第二阶段 GPU 时间成本与 Teacher 回退收益分析", "",
        f'本阶段用现有 **1,013 条 Validation** 的逐条预测、置信度、Token 用量和推理时间，估计各 Student 就绪后处理 **{cfg["horizon"]:,} 条未来热点请求** 的成本与分类质量。计价日期为 2026 年 11 月 27 日。所有金额均为美元，主场景假设 GPU 实例每小时 **${cfg["gpu_hourly_usd"]:.2f}**、服务占用率 **{cfg["utilization"]:.0%}**、Teacher 输入缓存比例 **{cfg["cache_fraction"]:.0%}**。GPU 单价是可调整的分析假设，不代表实际账单。', "",
        f'在这一场景下，全部调用 Teacher 的未来请求费用为 **${teacher["total_cost_usd"]:.4f}**。不计错误损失时，费用最低的是 **{fmt(cheapest)}**。增加 **Macro-F1 ≥ {cfg["min_macro_f1"]}** 的要求后，费用最低的是 **{fmt(constrained)}**。这两项选择来自同一验证集上的回顾性比较；错误损失提高后，最优策略会按后文列出的临界值改变。', "",
        f'若进一步要求验证集 Accuracy 至少达到 Teacher，且仍满足上述 Macro-F1 下限，最低费用策略是 **{fmt(teacher_quality)}**，Teacher 接管 {teacher_quality["fallback_rate"]:.2%} 的请求。这是本阶段较有实用价值的质量与费用折中；验证集上持平不等于已证明真实上线准确率不下降。纯粹把错误损失设为零会选出质量很低的 n0，因此最低计算费用不能单独作为部署建议。', "",
        '## 1 实验范围与可比较条件', "",
        '两个 Student 家族各有 n=0、100、200、500、1,000～9,000 共 13 个节点。Gemma3 使用原始 Quadro RTX 6000 FP32 LoRA 曲线，严格按生成结果评分，空回复算错；Embedding + LR 使用冻结 BGE 特征和已有分类头。Gemma3 n0 没有归档置信度，因此只参加纯 Student 比较。Gemma3 其他节点和所有 BGE 节点扫描 0～1、步长 0.01，另包含 0.995，共 102 个阈值。阈值为 0 的策略关闭额外置信度前向计算。', "",
        '每个训练节点视为独立部署选择，一次性投入只计该节点，不把此前所有研究训练相加。历史 Teacher 标注发生在前期服务阶段，作为共同成本单列；未来 5,000 条不包含训练样本。历史序列触发点取第 n 个有效 Teacher 标签的实际 sequence_no，例如无效标签会使触发位置略大于 n。最终 test 集保持未使用。', "",
        '这里的 5,000 条是对 Validation 分布的外推，没有新增 5,000 个独立观测，也未重训三种请求顺序。参考图中的独立门控验证规则没有被移植进本实验。', "",
        '## 2 GPU 时间与 API 费用如何统一', "",
        '使用包含配套 CPU 和内存的单 GPU 实例价格：`费用 = 占用秒数 × GPU 实例每小时价格 / 3600`。LR 虽在 CPU 上拟合，按仍占用该实例的墙钟时间计费。保留秒数是为了以后直接替换实际实例报价；不同 GPU 的速度与单价不能仅按显存或型号比例换算。', "",
        f'Teacher 价格来源：[SiliconFlow 官方价格页](https://www.siliconflow.com/pricing)，核对时 DeepSeek-V4.1-Flash-1017 每百万输入 Token $0.15、缓存输入 $0.003、输出 $0.60。本次计算采用输入 ${cfg["teacher_input_per_million"]:g}、缓存输入 ${cfg["teacher_cached_per_million"]:g}、输出 ${cfg["teacher_output_per_million"]:g}，可通过命令行覆盖。历史 ledger 没有缓存命中字段，未缓存费用是主场景；缓存比例 50% 和 90% 为敏感性假设。', "",
        f'这 1,013 条验证请求合计输入 **{evidence["input_tokens"]:,} Token**、输出 **{evidence["output_tokens"]:,} Token**，包含重试。平均每条 Teacher 费用为 **${teacher["policy_unit_cost_usd"]:.8f}**，即每千条约 **${1000 * teacher["policy_unit_cost_usd"]:.4f}**。费用按实际被转发样本逐条求和，没有用“总体平均单价 × 回退比例”替代。', "",
        '一次性投入 F 包含该节点训练准备、训练或特征编码与 LR 拟合、保存、部署加载，以及一次完整 Validation。Gemma3 原始训练日志只计优化阶段，因此其准备、加载、保存通过同一硬件补测组合估计；并非重新执行完整训练得到的一条端到端计时。n0 的核心训练费用为零，但加载、原型准备和验证仍有费用。', "",
        'Validation 的 reference 和 Teacher 答案复用既有实验数据，新增部署的 F 只计一次 Student 验证；既有验证标签收集费属于已发生的共同研究成本。', "",
        'Gemma3 各节点的适配器结构相同，部署加载使用 n9000 适配器三次新进程加载的平均值作为共同估计，训练加载单独测量基础模型及 LoRA 初始化。BGE 使用一次完整输入审计的耗时作为各节点共同准备开销，前缀编码则逐节点实测；LR 拟合沿用第一阶段已记录的时间。', "",
        '未来每条请求先付 Student 推理费，回退时再付 Teacher 费。Gemma3 使用既有严格生成耗时（包含重试）加输入裁剪补测；开启门控再加独立置信度前向耗时。BGE 使用单请求、分块 batch=1 的编码加一个分类头计算，置信度由同一次 softmax 得到。没有把 BGE 批量编码吞吐直接当作线上单请求延迟。', "",
        '主场景按任务实际占用时间付费。常驻实例的空闲摊销通过服务占用率 u 处理：`服务 GPU 费用 = 活跃服务秒数 × r / (3600u)`；训练保持实际占用时间。这里的 u 是付费时间中处理请求的比例，不是 nvidia-smi 的 GPU 利用率读数。Teacher 等待时间不额外占满 GPU：主模型假设可被其他请求或租户利用；独占、阻塞等待需要通过更低 u 或真实整机账单另行计入。', "",
        '未计开发人力、API 网络费用、持久化存储和监控等平台开销。模型加载使用本地已有权重，不包含首次下载；进程启动与 Python 导入不在模型加载计时内。', "",
        '## 3 各训练节点投入与单次替代节省', "",
        '| n | Gemma 训练秒数 | Gemma 无门控固定费用 | BGE LR 拟合秒数 | BGE 无门控固定费用 |',
        '|---:|---:|---:|---:|---:|']
    for n in sorted({p["n_train"] for p in pure}):
        g = next(t for t in training if t["model"] == "gemma" and t["n_train"] == n)
        b = next(t for t in training if t["model"] == "bge" and t["n_train"] == n)
        lines.append(f'| {n} | {g["training_seconds"]:.2f} | ${g["fixed_cost_no_gate_usd"]:.5f} | {b["training_seconds"]:.4f} | ${b["fixed_cost_no_gate_usd"]:.5f} |')
    lines += ["", 'BGE 固定费用包含该前缀历史文本的完整编码；表中的 LR 拟合秒数只指优化分类头。历史文本已缓存为特征时可以少付这一部分，但主场景不预先假设免费缓存。', "",
        '![训练成本](figures/01_training_cost.png)', "",
        '| 模型 n9000 | 单次纯 Student 费用 | 每次替代 Teacher 节省 | 开启门控后的 Student 侧费用 |', '|---|---:|---:|---:|']
    for family in ("gemma", "bge"):
        p = next(p for p in pure if p["model"] == family and p["n_train"] == 9000)
        gate = next(p for p in policies if p["model"] == family and p["n_train"] == 9000 and p["threshold"] == .8)
        lines.append(f'| {NAMES[family]} | ${p["student_unit_cost_usd"]:.8f} | ${p["marginal_saving_usd"]:.8f} | ${gate["student_unit_cost_usd"]:.8f} |')
    g9 = next(p for p in pure if p["model"] == "gemma" and p["n_train"] == 9000)
    b9 = next(p for p in policies if p["model"] == "bge" and p["n_train"] == 9000 and p["threshold"] == .68)
    lines += ["", '门控实际单次节省还要减去 Teacher 回退费用，因此上表最后一列仅是 Student 侧费用。各节点完整数据见 [训练成本表](training_costs.csv) 和 [全部策略表](policies.csv)。', "",
        f'还可以反推“在当前请求量、利用率和 Teacher 缓存假设下，多少钱一小时以内能够计算费用回本”：Gemma3 n9000 纯 Student 的临界 GPU 实例单价为 **${g9["max_profitable_gpu_hourly_usd"]:.4f}/小时**；BGE n9000、阈值 0.68 的临界值为 **${b9["max_profitable_gpu_hourly_usd"]:.2f}/小时**。这些是经济性临界值，不是硬件市场报价。实际租赁报价代入该边界和敏感性表，即可判断是否仍值得部署。', "",
        '## 4 回本曲线与训练时机', "",
        '`净节省(k) = k × (Teacher 平均单价 − 策略平均单次服务费用) − F`。若单次净节省为正，回本请求数为 `ceil(F / 单次净节省)`；否则不存在有限回本点。回本是计算费用回本，尚未加入错误损失。', "",
        '![部署后回本](figures/02_payback.png)', "",
        '上排是纯 Student，下排对每个 n 选取达到 Macro-F1 约束且费用最低的门控阈值。所有曲线都有相同的部署后 5,000 条窗口。与手绘图对应的下图将训练投入按历史触发位置错开；方形终点分别代表各自部署后的第 5,000 条，所以不共用流式任务终点。', "",
        '![训练时机](figures/03_training_timing.png)', "",
        '训练和准备费用在示意图中一次扣除，没有请求到达速率，因此训练耗时未转换成 Teacher 额外接管的请求量。示意图用 n1000、n2000、n9000 保持可读，全部节点的回本值和曲线数据均已导出。', "",
        '## 5 完成未来请求的总成本与分类质量', "",
        '| 模型 | n | 纯 Student 总成本 | 节省 | Accuracy | Macro-F1 | Teacher 一致率 | 回本请求数 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for p in pure:
        be = str(p["break_even_requests"]) if p["break_even_requests"] is not None else "无法回本"
        lines.append(f'| {NAMES[p["model"]]} | {p["n_train"]} | ${p["total_cost_usd"]:.4f} | {p["savings_percent"]:.2f}% | {p["accuracy"]:.2%} | {p["macro_f1"]:.4f} | {p["agreement"]:.2%} | {be} |')
    lines += ["", f'Teacher 的 Accuracy 为 {teacher["accuracy"]:.2%}、Macro-F1 为 {teacher["macro_f1"]:.4f}。合法标签一致率为 {teacher["agreement"]:.2%}，因为 1 条无效 Teacher 输出不计为合法标签一致。', "",
        '![成本准确率](figures/04_cost_accuracy.png)', "",
        '空心点是纯 Student，大实心点突出两个模型各自满足 Macro-F1 约束的最低费用门控策略及收益前沿的代表策略，浅色点是完整阈值扫描，菱形是 Teacher。连线表示本次候选策略的成本—准确率 Pareto 前沿，不意味着连线中间存在已测量的策略。右图放大接近 Teacher 的质量区间。', "",
        '![成本与质量](figures/05_cost_quality.png)', "",
        '![费用分解](figures/07_cost_components.png)', "",
        '历史 Teacher 费用在 `history_cost_usd` 单列。若查看包含历史服务的生命周期，双方都加同一历史成本 H：Student 总费用是 H+F+未来服务费用，Teacher 基线是 H+未来 Teacher 费用；净节省金额不变，节省百分比因分母变大而降低。不能只给 Student 加上历史标签费。这一列不包含其他研究训练与实验验证的共同费用。', "",
        '## 6 门控如何改变错误和费用', "",
        '回退规则为 `confidence < threshold`，等于阈值时仍用 Student。各候选策略都在同一批样本上先融合逐条预测，再重新计算 Accuracy 和 Macro-F1；Macro-F1 没有按覆盖率加权拼接。没有增加“空回复必转发”或 label_mass 门控。', "",
        '![门控取舍](figures/06_threshold_tradeoff.png)', "",
        '阈值提高使 Teacher 接管数量单调不减，费用也随之增加；但错误率可能局部上升，因为某些 Student 正确答案会被 Teacher 的错误答案替换。全回退策略仍先运行 Student，因而比直接调用 Teacher 多付固定投入和 Student 推理费用。', "",
        '| 模型 | n | 最便宜的达标阈值 | 回退比例 | 总费用 | 节省 | Accuracy | Macro-F1 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for p in best_gate:
        lines.append(f'| {NAMES[p["model"]]} | {p["n_train"]} | {p["threshold"]:.3g} | {p["fallback_rate"]:.2%} | ${p["total_cost_usd"]:.4f} | {p["savings_percent"]:.2f}% | {p["accuracy"]:.2%} | {p["macro_f1"]:.4f} |')
    lines += ["", '## 7 分类错误损失与最优策略', "",
        '设每次错误分类造成相同损失 λ。真实标签按 CFPB reference 定义，Student 和 Teacher 的错误均计损失，无效输出也算错误。对未来请求：', "",
        '`相对 Teacher 净收益 = Teacher 计算费用 − 策略计算费用 + λ × (Teacher 错误数 − 策略错误数)`。', "",
        f'Teacher 预期错误数为 {teacher["expected_errors"]:.2f}/{cfg["horizon"]:,}。这里允许小数，因为它是按验证集错误率外推的期望值。Teacher 策略净收益恒为零，始终参与最优策略选择。', "",
        '![错误损失净收益](figures/08_error_loss_benefit.png)', "",
        '以下切换点由候选策略净收益直线的上包络精确求交得到，具有相同斜率时保留费用最低的策略。边界点两种策略收益相同。', ""]
    for title, key in (("不设质量约束", "unconstrained"), ("Macro-F1 至少 0.6633", "macro_f1_constrained")):
        lines += [f'### {title}', "", '| 每次错误损失 λ 的范围 | 最优模型与门控 | 费用节省 | Accuracy |', '|---|---|---:|---:|']
        for interval in envelopes[key]:
            p = lookup[interval["policy_id"]]
            upper = f'${interval["lambda_to_usd"]:.8g}' if interval["lambda_to_usd"] is not None else "∞"
            lines.append(f'| ${interval["lambda_from_usd"]:.8g} ～ {upper} | {name(p)} | {p["savings_percent"]:.2f}% | {p["accuracy"]:.2%} |')
        lines.append("")
    lines += ['![价格与错误损失](figures/09_optimal_strategy.png)', "",
        '![利用率和缓存](figures/10_utilization_cache.png)', "",
        '这些最优点是本次验证集上、所列候选策略和成本假设范围内的最优。高错误损失会放大少量分类差异；如果某个混合模型在验证集上略超过 Teacher，不能据此保证真实生产环境也有同等优势。', "",
        '## 8 不确定性与补测一致性', "",
        f'采用 seed={cfg["seed"]}、{cfg["bootstrap"]:,} 次逐样本配对 Bootstrap，为纯 Student、代表门控策略及最优区间策略输出准确率、相对 Teacher 准确率差、Macro-F1、计算费用节省及多个 λ 下净收益的 95% 区间。每次同时重采样 Teacher 和 Student 的同一投诉，保留错误和 Token 用量的关联。详见 [Bootstrap 区间](bootstrap_intervals.csv)。', "",
        '这些区间条件于已选策略和给定价格、计时值，未校正同一验证集选择阈值的乐观偏差，也未覆盖真实未来请求的分布漂移。没有将预测的 5,000 条当作新的独立验证样本来人为缩窄区间。补测时间使用三次均值，原始逐条时间和各次结果一并保留。', ""]
    if bench:
        b_mismatch = max(d["label_mismatches"] for d in bench["bge_parity"].values())
        b_diff = max(d["max_probability_difference"] for d in bench["bge_parity"].values())
        g_mismatch = sum(d["label_mismatches"] for d in bench["gemma"].values())
        g_diff = max(d["max_confidence_difference"] for d in bench["gemma"].values())
        lines += [f'Gemma3 补测覆盖 12 个 checkpoint，每个完整验证集重复 3 次；与归档 five-way 标签累计不一致 {g_mismatch} 条，最大置信度差 {g_diff:.3g}。BGE 单请求推理相对归档 batch64 的每节点每次最大标签不一致数为 {b_mismatch}，最大概率差 {b_diff:.3g}。主图和主表使用归档质量及路由，配合单请求实测服务时间；单请求实际标签和置信度的结果另外在下表对照。', "",
            f'完整成功补测墙钟时间 {bench["benchmark_wall_seconds"]:.1f} 秒，包含多节点重复验证、冷启动子进程和研究开销，不作为单个部署的固定费用。之前缓存路径检查失败的尝试也不计入产品部署成本。冷加载使用新 Python 进程和已有权重，OS 文件缓存可热，CUDA 初始化在模型加载计时前；固定投入是组件估算。', ""]
    replay = read_csv(out / "batch1_replay_policies.csv")
    lines += ['### 单请求实测对照', "",
              '补充计算用 BGE 单请求实测的标签与置信度重跑同一套成本和门控扫描，三次重复分别保留；Gemma3 仍使用归档严格生成标签。这样可以检查批大小导致的边界变化是否影响上线策略。', "",
              '| 结果口径 | 费用最低且 Macro-F1 达标的策略 | 总费用 | Accuracy | Macro-F1 |',
              '|---|---|---:|---:|---:|',
              f'| 归档质量主分析 | {name(constrained)} | ${constrained["total_cost_usd"]:.4f} | {constrained["accuracy"]:.2%} | {constrained["macro_f1"]:.4f} |']
    for rep in range(3):
        r = min([r for r in replay if int(r["rep"]) == rep and float(r["macro_f1"]) >= cfg["min_macro_f1"]], key=lambda r: float(r["total_cost_usd"]))
        p = {**r, "n_train": int(r["n_train"]), "threshold": float(r["threshold"]) if r["threshold"] else None}
        lines.append(f'| 单请求重复 {rep + 1} | {name(p)} | ${float(r["total_cost_usd"]):.4f} | {float(r["accuracy"]):.2%} | {float(r["macro_f1"]):.4f} |')
    lines += ["", '单请求结果的完整最优区间见 [单请求收益切换点](batch1_replay_optimal_intervals.json)。细小的浮点差异可能跨过置信度阈值，甚至改变高错误损失下的最优区间，因此部署应固定批大小和精度，并重新确认阈值；这些实测对照仍使用同一 Validation，未提供独立测试保证。', "",
              '### 代表策略的配对不确定性', "", '| 策略 | 相对 Teacher 准确率差 | 95% 配对区间 | 计算费用节省 95% 区间 |', '|---|---:|---|---|']
    cis = {(r["policy_id"], r["metric"]): r for r in read_csv(out / "bootstrap_intervals.csv")}
    for ident in dict.fromkeys([cheapest["policy_id"], constrained["policy_id"], envelopes["unconstrained"][-1]["policy_id"]]):
        p = lookup[ident]
        accuracy_ci = cis[ident, "accuracy_difference_vs_teacher"]
        saving_ci = cis[ident, "savings_usd"]
        lines.append(f'| {name(p)} | {100 * (p["accuracy"] - teacher["accuracy"]):+.2f} 个百分点 | [{100 * float(accuracy_ci["ci_2.5"]):+.2f}, {100 * float(accuracy_ci["ci_97.5"]):+.2f}] 个百分点 | [${float(saving_ci["ci_2.5"]):.4f}, ${float(saving_ci["ci_97.5"]):.4f}] |')
    lines += ["", '这些区间只描述固定策略的样本不确定性。准确率差区间跨过零时，不能把点估计略高于 Teacher 写成稳定超越 Teacher。', "",
              '另外整理了已有 Gemma3 n9000 的 10 组 rank、alpha 和学习率尝试，见 [超参数成本附录](hyperparameter_core_cost_appendix.csv)。这里只按原始训练与严格生成时间给出核心费用下界，缺少对应的门控计时与完整部署开销，因此不混入主结果的最优策略候选。', ""]
    lines += ['## 9 如何复现与用于后续 PPT', "",
        '在原 Quadro RTX 6000 上补测，使用已有权重和正确的 Hugging Face 缓存路径，输出需选择新目录：', "",
        '```bash\nHF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false uv run --locked --extra embedding-lr --extra lora python code/benchmark_costs.py --output output/cost_benchmark_new\n```', "",
        '将补测目录归档到本目录 `benchmark/` 后，可在本地完全离线重新计算：', "",
        '```bash\nuv run --locked --extra embedding-lr --extra lora python code/cost_analysis.py\n\n# 换用实际 GPU 单价或服务占用率，保存为独立场景\nuv run --locked --extra embedding-lr --extra lora python code/cost_analysis.py --gpu-hourly-usd 1 --utilization 0.25 --output result/phase-2-cost-scenario\n```', "",
        '| 文件 | 用途 |', '|---|---|',
        '| [assumptions.json](assumptions.json) | 价格、未来请求数、质量约束和随机种子 |',
        '| [training_costs.csv](training_costs.csv) | 每个节点的训练、准备、加载、验证及固定费用 |',
        '| [policies.csv](policies.csv) | 全部策略的质量、成本、回退、回本和生命周期口径 |',
        '| [paired_cases.csv.gz](paired_cases.csv.gz) | 26 个节点逐条预测、置信度、计时与 Teacher 用量 |',
        '| [selected_routing.csv.gz](selected_routing.csv.gz) | 代表策略逐条最终预测、Teacher 调用和服务费用 |',
        '| [batch1_replay_policies.csv](batch1_replay_policies.csv) | BGE 单请求实际输出下的三次成本与质量复算 |',
        '| [payback_curves.csv](payback_curves.csv) | 纯 Student、代表门控和最优策略的回本曲线 |',
        '| [optimal_intervals.json](optimal_intervals.json) | 错误损失切换点的精确计算 |',
        '| [error_loss_curves.csv](error_loss_curves.csv) | 错误损失与净收益曲线数据 |',
        '| [sensitivity.csv](sensitivity.csv) | GPU 价格、占用率、缓存与错误损失下的选择 |',
        '| [source_sha256.json](source_sha256.json) | 参与计算的原始数据校验值 |',
        f'| [benchmark/summary.json]({benchmark_link}) | GPU 补测汇总、环境和一致性检查 |',
        '| figures/ | 10 组 PNG 与矢量 PDF，可直接用于 PPT |', "",
        'PPT 可按“训练投入 → 部署后回本 → 成本与质量前沿 → 门控取舍 → 错误损失决定策略”组织。结论要同时标明 GPU 单价、服务占用率、Teacher 缓存和错误损失假设，避免把某一场景的最优模型写成无条件结论。', ""]
    (out / "report.md").write_text("\n".join(lines).replace("5,000", f'{cfg["horizon"]:,}'))
