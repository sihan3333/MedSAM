"""Summarize box_robustness.jsonl into a table and a figure.

Every number in the outputs is recomputed from the per-box rows, so the
report can always be regenerated from the JSONL file alone.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DATASETS = {"kvasir-seg": ("Kvasir-SEG 内镜息肉", "#257de0"), "busi": ("BUSI 乳腺超声", "#f47230")}
PANELS = [
    ("expand", "画大：每边外扩（1024 尺度像素）"),
    ("shift", "画偏：整体平移（1024 尺度像素）"),
    ("shrink", "画小：每边内收（框宽高的比例）"),
]
THRESHOLD = 0.80


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def stats(values: list[float]) -> dict:
    v = np.asarray(values)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {
        "n": int(v.size),
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "mean": float(v.mean()),
        "below": float((v < THRESHOLD).mean()),
    }


def summarize(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["setting"], row["level"])].append(row["dice"])
    complete = defaultdict(int)
    for row in rows:
        complete[(row["dataset"], row["image"])] += 1
    summary = {key: stats(values) for key, values in grouped.items()}
    images = defaultdict(int)
    for (dataset, _image), count in complete.items():
        images[dataset] += 1
    return {"groups": summary, "images": dict(images)}


def level_label(setting: str, level: float) -> str:
    if setting == "tight":
        return "紧贴框"
    if setting == "shrink":
        return f"内收 {int(round(level * 100))}%"
    return f"{'外扩' if setting == 'expand' else '平移'} {int(level)} px"


def write_table(summary: dict, path: Path) -> None:
    lines = [
        f"| 数据集 | 框 | 图数 | 中位 Dice | 四分位范围 | 平均 Dice | Dice < {THRESHOLD:.2f} 的比例 |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    order = {"tight": 0, "expand": 1, "shift": 2, "shrink": 3}
    for (dataset, setting, level), s in sorted(summary["groups"].items(), key=lambda kv: (kv[0][0] != "kvasir-seg", order[kv[0][1]], kv[0][2])):
        lines.append(
            f"| {DATASETS[dataset][0]} | {level_label(setting, level)} | {s['n']} | {s['median']:.3f} | "
            f"{s['q1']:.3f}–{s['q3']:.3f} | {s['mean']:.3f} | {s['below'] * 100:.1f}% |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, (setting, title) in zip(axes, PANELS):
        for dataset, (name, color) in DATASETS.items():
            levels = sorted(level for (d, s, level) in summary["groups"] if d == dataset and s == setting)
            if not levels:
                continue
            tight = summary["groups"][(dataset, "tight", 0)]
            xs = [0] + [level * 100 if setting == "shrink" else level for level in levels]
            pts = [tight] + [summary["groups"][(dataset, setting, level)] for level in levels]
            med = [p["median"] for p in pts]
            ax.fill_between(xs, [p["q1"] for p in pts], [p["q3"] for p in pts], color=color, alpha=0.12, linewidth=0)
            ax.plot(xs, med, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=name, zorder=3)
        ax.axhline(THRESHOLD, color=muted, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        if setting != "shrink":
            ax.axvspan(0, 20, color="#f2f2f2", zorder=0)
            ax.text(10, 0.03, "训练扰动\n范围内", ha="center", va="bottom", fontsize=8.5, color=muted)
        ax.set_title(title, fontsize=11, color=ink, loc="left")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors=muted, labelsize=9)
        ax.set_xlabel("%" if setting == "shrink" else "px", color=muted, fontsize=9, loc="right")
    axes[0].set_ylabel("Dice（中位数，阴影为四分位范围）", color=muted, fontsize=9)
    axes[2].text(axes[2].get_xlim()[1], THRESHOLD + 0.015, f"启用门槛假设 {THRESHOLD:.2f}", ha="right", va="bottom", fontsize=8.5, color=muted)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=2, frameon=False, fontsize=9)
    counts = "，".join(f"{DATASETS[d][0]} {n} 张" for d, n in summary["images"].items())
    fig.suptitle(f"MedSAM 提示框质量与分割效果（框由金标准外接框模拟，非真人画框；{counts}）", fontsize=11.5, color=ink, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=160, facecolor="white")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("platform/data/benchmarks/box_robustness.jsonl"))
    parser.add_argument("--table", type=Path, default=Path("docs/box_robustness_table.md"))
    parser.add_argument("--figure", type=Path, default=Path("docs/box_robustness.png"))
    args = parser.parse_args()
    summary = summarize(load(args.input))
    args.table.parent.mkdir(parents=True, exist_ok=True)
    write_table(summary, args.table)
    plot(summary, args.figure)
    print(args.table.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
