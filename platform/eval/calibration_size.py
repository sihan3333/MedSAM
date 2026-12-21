"""How many labelled images does a new modality need before its threshold can be trusted?

The stability threshold does not transfer between modalities (0.898 for
Kvasir-SEG, 0.859 for BUSI), so every new modality must first label a small
calibration set. This script measures how small that set can be.

For each dataset, box scope and N, it draws N whole images (all their boxes
together) from the calibration half, picks the threshold the same way
analyze_confidence.py does, and reports the result on the whole test half.
Each N is repeated with different random draws. The question answered is:
with N images, how often does the chosen threshold break the 5% risk limit
on images it has not seen?
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

EVAL = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("annotation_eval.analyze_confidence", EVAL / "analyze_confidence.py")
conf = importlib.util.module_from_spec(spec)
sys.modules["annotation_eval.analyze_confidence"] = conf
spec.loader.exec_module(conf)

SIGNAL = "stability"
SIZES = (10, 20, 50, 100, 200)
REPEATS = 20
SEED = 20261221
SCOPES = {"all": "全部 12 种框", "tight": "只看紧贴框"}
CONFIDENCE = 0.95


def pick_threshold_upper(score: np.ndarray, dice: np.ndarray) -> float | None:
    """Lowest threshold whose accepted set has a one-sided 95% Clopper-Pearson
    upper bound on the bad rate at or below TARGET_RISK.

    pick_threshold puts the calibration bad rate right at the limit, so on new
    images it overshoots about half the time. This rule leaves a margin that
    shrinks as the calibration set grows.
    """
    order = np.argsort(-score)
    bad = np.cumsum(dice[order] < conf.FAIL)
    accepted = np.arange(1, len(bad) + 1)
    upper = np.where(bad >= accepted, 1.0, beta.ppf(CONFIDENCE, bad + 1, np.maximum(accepted - bad, 1)))
    ok = np.nonzero(upper <= conf.TARGET_RISK)[0]
    if len(ok) == 0:
        return None
    return float(score[order][ok.max()])


RULES = {"point": ("点估计（与 analyze_confidence.py 相同）", conf.pick_threshold),
         "upper": ("95% 上界", pick_threshold_upper)}


def sample_thresholds(rows: list[dict], n: int, repeats: int, seed: int, rule: str = "point") -> list[dict]:
    calib_images = sorted({row["image"] for row in rows if conf.is_calibration(row["image"])})
    if n > len(calib_images):
        raise ValueError(f"N={n} is larger than the {len(calib_images)} calibration images")
    test = [row for row in rows if not conf.is_calibration(row["image"])]
    test_score = np.array([row[SIGNAL] for row in test])
    test_dice = np.array([row["dice"] for row in test])
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(repeats):
        chosen = set(rng.choice(calib_images, size=n, replace=False).tolist())
        picked = [row for row in rows if row["image"] in chosen]
        threshold = RULES[rule][1](
            np.array([row[SIGNAL] for row in picked]),
            np.array([row["dice"] for row in picked]),
        )
        results.append({
            "images": sorted(chosen),
            "calibration_rows": len(picked),
            "threshold": threshold,
            "test": conf.route(test_score, test_dice, threshold),
        })
    return results


def summarize(results: list[dict]) -> dict:
    found = [r for r in results if r["threshold"] is not None]
    thresholds = [r["threshold"] for r in found]
    risks = [r["test"]["risk"] for r in found if r["test"]["risk"] is not None]
    return {
        "repeats": len(results),
        "no_threshold": len(results) - len(found),
        "over_risk": sum(1 for r in found if r["test"]["risk"] is not None and r["test"]["risk"] > conf.TARGET_RISK),
        "median_threshold": float(np.median(thresholds)) if thresholds else None,
        "min_threshold": min(thresholds) if thresholds else None,
        "max_threshold": max(thresholds) if thresholds else None,
        "median_coverage": float(np.median([r["test"]["coverage"] for r in found])) if found else None,
        "median_risk": float(np.median(risks)) if risks else None,
        "p90_risk": float(np.percentile(risks, 90)) if risks else None,
    }


def fmt(value, pct=False):
    if value is None:
        return "—"
    return f"{value * 100:.1f}%" if pct else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("platform/data/benchmarks/confidence.jsonl"))
    parser.add_argument("--raw", type=Path, default=Path("platform/data/benchmarks/calibration_size.jsonl"))
    parser.add_argument("--table", type=Path, default=Path("docs/calibration_size_table.md"))
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    rows = conf.load(args.input)
    lines = [
        f"用稳定性分数定门槛：从定门槛半边随机抽 N 张图（每张图的所有框一起抽），"
        f"在完整测试半边上看结果。每个 N 重复 {args.repeats} 次，种子 {args.seed}。"
        f"不合格是 Dice < {conf.FAIL:.2f}，风险上限 {conf.TARGET_RISK:.0%}。"
        f"“全部 12 种框”里同一张图的 12 行彼此相关，95% 上界按行计算，会比真实的不确定性偏乐观。\n",
    ]
    raw = []
    for rule, (rule_title, _) in RULES.items():
        for scope, title in SCOPES.items():
            scoped = rows if scope == "all" else [row for row in rows if row["setting"] == "tight"]
            lines += [
                f"### {rule_title} · {title}\n",
                "| 数据集 | N 张图 | 定不出门槛 | 测试半边风险超 5% | 门槛中位（范围） | 自动通过中位 | 通过中不合格中位 | 通过中不合格 P90 |",
                "|---|---:|---:|---:|---|---:|---:|---:|",
            ]
            for dataset, label in conf.DATASETS.items():
                subset = [row for row in scoped if row["dataset"] == dataset]
                if not subset:
                    continue
                available = len({row["image"] for row in subset if conf.is_calibration(row["image"])})
                for n in SIZES:
                    if n > available:
                        continue
                    results = sample_thresholds(subset, n, args.repeats, args.seed + n, rule)
                    s = summarize(results)
                    raw.append({"rule": rule, "scope": scope, "dataset": dataset, "n": n, **s})
                    span = "—" if s["median_threshold"] is None else (
                        f"{s['median_threshold']:.3f}（{s['min_threshold']:.3f}–{s['max_threshold']:.3f}）")
                    lines.append(
                        f"| {label} | {n} | {s['no_threshold']}/{s['repeats']} | {s['over_risk']}/{s['repeats']} | "
                        f"{span} | {fmt(s['median_coverage'], True)} | {fmt(s['median_risk'], True)} | "
                        f"{fmt(s['p90_risk'], True)} |"
                    )
            lines.append("")
    text = "\n".join(lines)
    args.table.parent.mkdir(parents=True, exist_ok=True)
    args.table.write_text(text, encoding="utf-8")
    args.raw.parent.mkdir(parents=True, exist_ok=True)
    args.raw.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw) + "\n", encoding="utf-8")
    sys.stdout.buffer.write(text.encode("utf-8"))


if __name__ == "__main__":
    main()
