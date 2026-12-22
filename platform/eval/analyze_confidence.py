"""Can MedSAM's confidence decide which masks skip human review?

Reads confidence.jsonl (one row per image x box) and answers, per dataset and
per signal (predicted_iou, stability):

1. Ranking: Spearman correlation with Dice, and AUROC for telling a bad mask
   (Dice < FAIL) from a good one.
2. Routing: auto-accept masks whose score is at or above a threshold and send
   the rest to a person. The threshold is chosen on a calibration half of the
   images (the lowest score whose auto-accepted set has at most TARGET_RISK bad
   masks) and reported on the other half, so the threshold never sees the
   images it is judged on. Images are split by a hash of the file name.

"All boxes" mixes the tight box with every perturbed box, a stand-in for
imperfect human boxes. All boxes are simulated from ground truth.
"""

import argparse
import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

FAIL = 0.80
TARGET_RISK = 0.05
SIGNALS = {"predicted_iou": "模型自带 IoU 分数", "stability": "稳定性分数"}
DATASETS = {"kvasir-seg": "Kvasir-SEG 内镜息肉", "busi": "BUSI 乳腺超声"}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_calibration(image: str) -> bool:
    return zlib.crc32(image.encode("utf-8")) % 2 == 0


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def auroc(score: np.ndarray, bad: np.ndarray) -> float | None:
    """Probability that a good mask scores higher than a bad one (ties count half)."""
    good_scores, bad_scores = score[~bad], score[bad]
    if len(good_scores) == 0 or len(bad_scores) == 0:
        return None
    order = np.argsort(np.concatenate([bad_scores, good_scores]), kind="mergesort")
    values = np.concatenate([bad_scores, good_scores])[order]
    ranks = np.empty(len(values))
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[j + 1] == values[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2 + 1
        i = j + 1
    rank_of = np.empty(len(values))
    rank_of[order] = ranks
    good_rank_sum = rank_of[len(bad_scores):].sum()
    n_good, n_bad = len(good_scores), len(bad_scores)
    return float((good_rank_sum - n_good * (n_good + 1) / 2) / (n_good * n_bad))


def pick_threshold(score: np.ndarray, dice: np.ndarray) -> float | None:
    """Lowest threshold whose auto-accepted set keeps bad masks at or below TARGET_RISK."""
    order = np.argsort(-score)
    bad = (dice[order] < FAIL).astype(float)
    risk = np.cumsum(bad) / np.arange(1, len(bad) + 1)
    ok = np.nonzero(risk <= TARGET_RISK)[0]
    if len(ok) == 0:
        return None
    k = ok.max()
    return float(score[order][k])


def route(score: np.ndarray, dice: np.ndarray, threshold: float | None) -> dict:
    bad = dice < FAIL
    if threshold is None:
        accepted = np.zeros_like(bad)
    else:
        accepted = score >= threshold
    n_acc = int(accepted.sum())
    return {
        "threshold": threshold,
        "n": int(len(dice)),
        "bad_rate": float(bad.mean()),
        "coverage": float(accepted.mean()),
        "risk": None if n_acc == 0 else float(bad[accepted].mean()),
        "bad_caught": None if bad.sum() == 0 else float((bad & ~accepted).sum() / bad.sum()),
    }


def analyze(rows: list[dict], scope: str) -> dict:
    if scope == "tight":
        rows = [row for row in rows if row["setting"] == "tight"]
    out = {}
    for dataset in DATASETS:
        subset = [row for row in rows if row["dataset"] == dataset]
        if not subset:
            continue
        dice = np.array([row["dice"] for row in subset])
        calib = np.array([is_calibration(row["image"]) for row in subset])
        images = len({row["image"] for row in subset})
        for signal in SIGNALS:
            score = np.array([row[signal] for row in subset])
            threshold = pick_threshold(score[calib], dice[calib])
            out[(dataset, signal)] = {
                "images": images,
                "spearman": spearman(score, dice),
                "auroc": auroc(score, dice < FAIL),
                "test": route(score[~calib], dice[~calib], threshold),
            }
    return out


def fmt(value, pct=False):
    if value is None:
        return "—"
    return f"{value * 100:.1f}%" if pct else f"{value:.3f}"


def table(result: dict) -> str:
    lines = [
        "| 数据集 | 信号 | 图数 | Spearman | AUROC | 门槛 | 测试半边：结果数 | 本来不合格 | 自动通过 | 通过中不合格 | 不合格被拦下 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (dataset, signal), r in result.items():
        t = r["test"]
        lines.append(
            f"| {DATASETS[dataset]} | {SIGNALS[signal]} | {r['images']} | {fmt(r['spearman'])} | {fmt(r['auroc'])} | "
            f"{fmt(t['threshold'])} | {t['n']} | {fmt(t['bad_rate'], True)} | {fmt(t['coverage'], True)} | "
            f"{fmt(t['risk'], True)} | {fmt(t['bad_caught'], True)} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("platform/data/benchmarks/confidence.jsonl"))
    parser.add_argument("--output", type=Path, default=None, help="write the markdown tables here")
    args = parser.parse_args()
    rows = load(args.input)
    parts = [f"Dice < {FAIL:.2f} 算不合格；门槛在定门槛半边上选，使自动通过里不合格 ≤ {TARGET_RISK:.0%}。\n"]
    for scope, title in [("all", "全部 12 种框（模拟画得不准的框）"), ("tight", "只看紧贴框")]:
        parts.append(f"### {title}\n\n{table(analyze(rows, scope))}\n")
    text = "\n".join(parts)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
