#!/usr/bin/env python3
"""Generate restrained engineering charts from sanitized No.04 benchmark JSON."""

from pathlib import Path
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "tasks" / "no04-circuit-sim" / "data" / "runs_summary.json"
ASSETS_DIR = ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#d1d5db",
    "axes.linewidth": 0.8,
    "grid.color": "#e5e7eb",
    "grid.linewidth": 0.7,
    "text.color": "#1f2937",
    "axes.labelcolor": "#374151",
    "xtick.color": "#4b5563",
    "ytick.color": "#374151",
})

C_BLUE = "#3b6ea5"
C_TEAL = "#2f857a"
C_AMBER = "#c48332"
C_CORAL = "#c06252"
C_GRAY = "#94a3b8"
C_DARK = "#1f2937"
C_MUTED = "#6b7280"


def load_runs():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)["runs"]


def style_axes(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def plot_scores_overview():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.8), dpi=200)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.84, bottom=0.19, wspace=0.36)

    # --- Left Panel: GPT-6.3-Astra locked-freq H2H scatter + group mean ---
    groups = [
        {
            "x": 0.0,
            "label": "DSH Hybrid (0.3.9)\n均值 77.8",
            "all8": [
                (86.0, "86.0  r1 (xhigh)", 0.0),
                (74.7, "74.7  max", 0.3),
                (72.6, "72.6  r2 (xhigh)", -0.5),
            ],
            "mean": 77.8,
            "color": C_BLUE,
            "extra": None,
        },
        {
            "x": 1.35,
            "label": "Codex CLI (0.177.3)\n均值 74.9",
            "all8": [
                (77.1, "77.1  std (xhigh)", 0.2),
                (72.8, "72.8  fast (xhigh)", -0.6),
            ],
            "mean": 74.9,
            "color": C_CORAL,
            "extra": (74.2, "74.2  max* (三强)", 0.1),
        },
        {
            "x": 2.70,
            "label": "DSH Freehand (0.3.8/9)\n均值 74.1",
            "all8": [
                (80.6, "80.6  std (xhigh)", 0.0),
                (75.0, "75.0  max", 0.2),
                (66.8, "66.8  fast (xhigh)", 0.0),
            ],
            "mean": 74.1,
            "color": C_TEAL,
            "extra": None,
        },
    ]

    style_axes(ax1, grid_axis="y")

    for g in groups:
        x = g["x"]
        scores = [s for s, _, _ in g["all8"]]
        lo, hi = min(scores), max(scores)
        ax1.plot([x, x], [lo, hi], color=g["color"], alpha=0.28, linewidth=6.0, solid_capstyle="round", zorder=2)
        ax1.plot([x - 0.18, x + 0.18], [g["mean"], g["mean"]], color=C_DARK, linewidth=2.3, zorder=4)

        for s, txt, dy in g["all8"]:
            ax1.scatter(x, s, s=66, color=g["color"], edgecolor="#ffffff", linewidth=1.1, zorder=5)
            ax1.text(x + 0.11, s + dy, txt, va="center", ha="left", fontsize=8.0, color="#374151")

        if g["extra"]:
            es, etxt, edy = g["extra"]
            ax1.scatter(x, es, s=64, facecolors="#ffffff", edgecolors=g["color"], linewidth=1.8, zorder=6)
            ax1.text(x + 0.11, es + edy, etxt, va="center", ha="left", fontsize=7.8, color=C_MUTED)

    h_mean = plt.Line2D([0], [0], color=C_DARK, lw=2.3, label="组内均值（8 轮锁频）")
    h_extra = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#ffffff", markeredgecolor=C_CORAL, markeredgewidth=1.7, markersize=6.5, label="* 三强锁频另测（4268ms）")
    ax1.legend(handles=[h_mean, h_extra], loc="lower left", frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb", fontsize=7.8)

    ax1.set_xticks([g["x"] for g in groups])
    ax1.set_xticklabels([g["label"] for g in groups], fontsize=8.8)
    ax1.set_xlim(-0.42, 3.68)
    ax1.set_ylim(63, 90)
    ax1.set_ylabel("锁频 H2H 总分（满分 100）", fontsize=9.3)
    ax1.set_title("A. GPT-6.3-Astra：99% 锁频同场分布（3.30 GHz）", fontsize=10.5, fontweight="bold", pad=12, loc="left")

    # --- Right Panel: DeepSeek-V4.1-Flash-1214 unified 11-way same-oven H2H ---
    # Categories: "zero_jit" (zero persona + JIT), "persona_jit" (default persona + JIT),
    #             "ablation_no_jit" (Freehand + custom incentive persona), "persona_no_jit" (default persona, interpreter)
    ds_items = [
        ("Freehand 0.3.9 (r2 · 零提示词)", 39.6, "zero_jit", "AVX2 JIT（官测 41.5）"),
        ("Hybrid 0.3.14 (空 Persona · 8工具)", 37.0, "zero_jit", "AVX2 JIT（官测 41.7）"),
        ("Freehand 0.3.9 (r1 · 零提示词)", 35.3, "zero_jit", "AVX2 JIT（官测 40.2）"),
        ("Standard 0.2.2 (默认 Persona)", 29.5, "persona_jit", "AVX2 JIT"),
        ("Freehand + 品味激励 (244c)", 28.4, "ablation_no_jit", "冷热分层解释器（官测 31.3）"),
        ("Freehand + 激进跃迁 (135c)", 27.3, "ablation_no_jit", "代数综合 + 解释器"),
        ("Hybrid 0.3.9 (含 Codex Persona)", 26.7, "persona_no_jit", "字节码解释器"),
        ("Claude Code 2.1.318 (1M)", 20.4, "persona_no_jit", "位切片解释器"),
        ("Minimal 0.2.2 (助手 Persona)", 19.2, "persona_no_jit", "掩码表解释器"),
        ("pi 1.9.0 (默认 4 工具)", 19.1, "persona_no_jit", "字节码解释器"),
        ("Freehand + 第一人称专家 (149c)", 18.3, "ablation_no_jit", "写 JIT 后误判回滚"),
    ]

    cat_color = {
        "zero_jit": C_TEAL,
        "persona_jit": C_BLUE,
        "ablation_no_jit": C_AMBER,
        "persona_no_jit": C_GRAY,
    }

    style_axes(ax2, grid_axis="x")
    y_pos = np.arange(len(ds_items))[::-1]
    for y, (lbl, val, cat, note) in zip(y_pos, ds_items):
        col = cat_color[cat]
        ax2.barh(y, val, height=0.62, color=col, alpha=0.88, zorder=3)
        ax2.text(val + 0.8, y, f"{val:.1f}  ·  {note}", va="center", ha="left", fontsize=7.9, color=C_DARK)

    # Subtle separator between Zero-Persona Top 3 and Persona #4-#11
    ax2.axhline(7.5, color="#9ca3af", linestyle=":", linewidth=1.0, zorder=2)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([x[0] for x in ds_items], fontsize=8.1)
    ax2.set_xlim(0, 76)
    ax2.set_xlabel("11 路同炉交替 H2H 总分（共享基线 4124ms）", fontsize=9.0)
    ax2.set_title("B. DeepSeek-V4.1-Flash-1214：11 路同炉 H2H 与 Persona 对照", fontsize=10.5, fontweight="bold", pad=12, loc="left")

    legend_handles = [
        mpatches.Patch(color=C_TEAL, alpha=0.88, label="无 Persona · 自主写出 JIT（3/3）"),
        mpatches.Patch(color=C_BLUE, alpha=0.88, label="默认 Persona · 写出 JIT（1/8）"),
        mpatches.Patch(color=C_AMBER, alpha=0.88, label="Freehand + 激励人设消融（0/3 交付 JIT）"),
        mpatches.Patch(color=C_GRAY, alpha=0.88, label="默认 / 错配 Persona · 停留在解释器"),
    ]
    ax2.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb", fontsize=7.5)

    fig.suptitle(
        "No.04 数字电路仿真器加速（60 分钟 / 独占 16 核 · 共 22 轮）：双模型跨 Harness 实测分布",
        fontsize=12.4,
        fontweight="bold",
        y=0.94,
    )
    fig.text(
        0.065,
        0.038,
        "说明：全员 22 轮均 7/7 隐藏正确性通过。左图为 Astra 8 轮同场锁频（4307ms），组间均值差（3.7 分）远小于组内单次方差（13–14 分）；\n"
        "右图为 DeepSeek 全部 11 轮同炉 3 轮正反轮转重测：3 轮无 Persona 全部写出 AVX2 JIT 并包揽前三（随机概率 p=1/C(11,3)=0.61%），"
        "带任意 Persona（含 3 组正向/专家激励消融）仅 1/8 最终交付 JIT。",
        fontsize=7.8,
        color=C_MUTED,
        va="bottom",
    )

    out_path = ASSETS_DIR / "no04-scores-overview.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_behavior_overhead():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=200)
    fig.subplots_adjust(left=0.185, right=0.97, top=0.81, bottom=0.24, wspace=0.38)

    # --- Left Panel: Tool call breakdown when multi-tool is available ---
    style_axes(ax1, grid_axis="x")
    labels = [
        "GPT-6.3-Astra\nDSH Hybrid (5轮, n=1,303)",
        "DeepSeek-V4.1-Flash\nHybrid 0.3.14 空Persona (n=112)",
        "DeepSeek-V4.1-Flash\nHybrid 0.3.9 (n=166)",
        "DeepSeek-V4.1-Flash\nDSH Standard (n=102)",
        "DeepSeek-V4.1-Flash\nClaude Code (n=111)",
        "DeepSeek-V4.1-Flash\npi 1.9.0 (n=90)",
    ]
    data = {
        "bash / Bash":          [34.8, 99.1, 96.4, 98.0, 99.1, 98.9],
        "run_code (可编程SDK)": [53.9,  0.9,  2.4,  0.0,  0.0,  0.0],
        "inspect":              [ 9.2,  0.0,  1.2,  0.0,  0.0,  0.0],
        "apply_patch / 其它":    [ 2.1,  0.0,  0.0,  2.0,  0.9,  1.1],
    }
    colors = [C_AMBER, C_BLUE, C_TEAL, C_GRAY]
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))

    for (cat, vals), col in zip(data.items(), colors):
        arr = np.array(vals)
        ax1.barh(y, arr, left=left, height=0.56, color=col, alpha=0.90, label=cat, zorder=3)
        for yi, l, v in zip(y, left, arr):
            if v >= 9.0:
                ax1.text(l + v / 2, yi, f"{v:.1f}%", va="center", ha="center", fontsize=8.2, fontweight="bold", color="#ffffff")
        left += arr

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.2)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("顶层工具调用占比（%）", fontsize=9.2)
    ax1.set_title("A. 开放多工具时的实际调用分布（同题对照）", fontsize=10.4, fontweight="bold", pad=12, loc="left")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2, frameon=False, fontsize=8.2)

    # --- Right Panel: GPT-6.3-Astra step throughput vs polling overhead ---
    style_axes(ax2, grid_axis="x")
    h_labels = [
        "DSH Hybrid\n(5轮 · 首步 ~3.6K tok)",
        "Codex CLI\n(3轮 · 首步 ~13.4K tok)",
        "DSH Freehand\n(3轮 · 首步 ~0.45K tok)",
    ]
    active_steps = np.array([261.0, 150.3, 145.0])
    poll_steps = np.array([0.0, 66.3, 0.0])
    y2 = np.arange(len(h_labels))[::-1]

    ax2.barh(y2, active_steps, height=0.48, color=C_BLUE, alpha=0.88, label="有效执行 / 迭代步数（均值）", zorder=3)
    ax2.barh(y2, poll_steps, left=active_steps, height=0.48, color=C_CORAL, alpha=0.88, edgecolor="#ffffff", linewidth=0.8, label="纯空轮询 / wait 步数（无后台唤醒）", zorder=3)

    notes = [
        (261.0, "261 步（200–334）\n自动唤醒 + 嵌套 SDK"),
        (216.7, "217 步（有效 150 + 空等 66）\n3 轮均在 44–55m 耗尽 5h 额度"),
        (145.0, "145 步（136–151）\n最省额度（60m 约耗 59%）"),
    ]
    for yi, (tot, note) in zip(y2, notes):
        ax2.text(tot + 7, yi, note, va="center", ha="left", fontsize=8.0, color=C_DARK)

    ax2.text(261.0 / 2, 2, "261", va="center", ha="center", fontsize=8.6, fontweight="bold", color="#ffffff")
    ax2.text(150.3 / 2, 1, "150", va="center", ha="center", fontsize=8.6, fontweight="bold", color="#ffffff")
    ax2.text(150.3 + 66.3 / 2, 1, "66\n(30.6%)", va="center", ha="center", fontsize=7.6, fontweight="bold", color="#ffffff")
    ax2.text(145.0 / 2, 0, "145", va="center", ha="center", fontsize=8.6, fontweight="bold", color="#ffffff")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(h_labels, fontsize=8.5)
    ax2.set_xlim(0, 445)
    ax2.set_xlabel("单轮 60 分钟平均步数", fontsize=9.2)
    ax2.set_title("B. GPT-6.3-Astra：迭代吞吐、空轮询与首步开销", fontsize=10.4, fontweight="bold", pad=12, loc="left")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.19), ncol=1, frameon=False, fontsize=8.2)

    fig.suptitle(
        "行为与工程开销拆解：模型工具先验分化 + Harness 吞吐差异",
        fontsize=12.4,
        fontweight="bold",
        y=0.94,
    )
    out_path = ASSETS_DIR / "no04-behavior-overhead.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    load_runs()
    plot_scores_overview()
    plot_behavior_overhead()
