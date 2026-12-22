"""Summarize the timing study: how much review time does the stability rule save?

Reads the batch manifest written by build_timing_batch.py and, for every task,
the latest annotation, the prediction it was made on, and the b0-stability
judgement of that prediction. Review time is opened_at to submit.

Strategies:
- S1 review all: every image is reviewed. This is what the platform does today.
- S2 stability rule: images whose score is at or above the modality's threshold
  are auto-accepted with the model's mask; the rest are reviewed. The
  threshold is chosen on the calibration half of confidence.jsonl (all 12
  boxes, as user-drawn boxes are imperfect), by both the point rule of
  analyze_confidence.py and the 95% upper-bound rule of calibration_size.py.

Every image was reviewed once; S2's time is the sum of the measured times of
the images it would still send to a person. This is per-image measurement
summed per strategy, not a separate run per strategy, so effects of ordering
and of a shorter queue are not measured.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

EVAL = Path(__file__).resolve().parent
MAX_SECONDS = 600
FAIL = 0.80
DROP_LABELS = {"not_annotated": "未标注", "no_opened_at": "缺打开时间", "no_score": "缺稳定性分数",
               "over_10_min": "单张超过 10 分钟"}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def split_valid(records: list[dict]) -> tuple[list[dict], dict]:
    """Drop images without a usable review time. Dropped images leave every strategy."""
    valid, dropped = [], {"not_annotated": 0, "no_opened_at": 0, "no_score": 0, "over_10_min": 0}
    for record in records:
        if record.get("seconds") is None and not record.get("annotated", True):
            dropped["not_annotated"] += 1
        elif record.get("seconds") is None:
            dropped["no_opened_at"] += 1
        elif record["seconds"] > MAX_SECONDS:
            dropped["over_10_min"] += 1
        elif record.get("score") is None:
            dropped["no_score"] += 1
        else:
            valid.append(record)
    return valid, dropped


def strategy(records: list[dict], threshold: float | None) -> dict:
    """threshold None means review everything (S1)."""
    auto = [r for r in records if threshold is not None and r["score"] >= threshold]
    reviewed = [r for r in records if not (threshold is not None and r["score"] >= threshold)]
    leaked = [r for r in auto if r["pred_dice"] < FAIL]
    final = [r["pred_dice"] for r in auto] + [r["human_dice"] for r in reviewed]
    times = [r["seconds"] for r in reviewed]
    return {
        "threshold": threshold,
        "n": len(records),
        "reviewed": len(reviewed),
        "auto": len(auto),
        "total_seconds": float(sum(times)),
        "median_seconds": float(np.median(times)) if times else None,
        "leaked": len(leaked),
        "leak_rate": len(leaked) / len(records) if records else None,
        "final_median_dice": float(np.median(final)) if final else None,
    }


def summarize(records: list[dict], thresholds: dict[str, dict[str, float | None]]) -> dict:
    """thresholds: {rule: {dataset: threshold}}."""
    valid, dropped = split_valid(records)
    out = {"dropped": dropped, "groups": {}}
    groups = {dataset: [r for r in valid if r["dataset"] == dataset] for dataset in sorted({r["dataset"] for r in valid})}
    for dataset, rows in groups.items():
        result = {
            "bad_in_batch": sum(1 for r in rows if r["pred_dice"] < FAIL),
            "S1": strategy(rows, None),
        }
        for rule, by_dataset in thresholds.items():
            result[f"S2-{rule}"] = strategy(rows, by_dataset.get(dataset))
        out["groups"][dataset] = result
    return out


def fmt(value, kind=""):
    if value is None:
        return "—"
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "s":
        return f"{value:.0f} 秒" if value >= 1 else f"{value:.1f} 秒"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def table(summary: dict, labels: dict[str, str], rule_titles: dict[str, str]) -> str:
    lines = [
        "**逐张实测、按策略汇总；n=1；标注员即实验设计者。** 每张图只复核一次，"
        "S2 的耗时是它仍需人看的那些图的实测耗时之和，排序和队列变短的效果没有测到。\n",
        "剔除：" + "，".join(f"{DROP_LABELS[k]} {v} 张" for k, v in summary["dropped"].items()) + "。\n",
        "| 模态 | 策略 | 门槛 | 人看张数 | 自动通过 | 总耗时 | 省下 | 每张中位耗时 | 漏网（坏图被自动通过） | 批次最终中位 Dice |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, result in summary["groups"].items():
        base = result["S1"]["total_seconds"]
        for key, r in result.items():
            if key == "bad_in_batch":
                continue
            name = "S1 全看" if key == "S1" else f"S2 稳定性 · {rule_titles[key[3:]]}"
            saved = None if not base else 1 - r["total_seconds"] / base
            lines.append(
                f"| {labels[dataset]}（{r['n']} 张，坏图 {result['bad_in_batch']}） | {name} | {fmt(r['threshold'])} | "
                f"{r['reviewed']} | {r['auto']} | {fmt(r['total_seconds'], 's')} | {fmt(saved, 'pct')} | "
                f"{fmt(r['median_seconds'], 's')} | {r['leaked']}（{fmt(r['leak_rate'], 'pct')}） | "
                f"{fmt(r['final_median_dice'])} |"
            )
    return "\n".join(lines) + "\n"


def load_records(manifest: dict, benchmarks: Path, data_root: Path) -> list[dict]:
    app_spec = importlib.util.spec_from_file_location(
        "annotation_app", EVAL.parent / "app" / "__init__.py", submodule_search_locations=[str(EVAL.parent / "app")])
    app = importlib.util.module_from_spec(app_spec)
    sys.modules["annotation_app"] = app
    app_spec.loader.exec_module(app)
    from PIL import Image
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import Session

    from annotation_app.dice import dice
    from annotation_app.models import Annotation, Prediction, PredictionJudgement
    from annotation_app.settings import Settings

    def mask(path: Path) -> np.ndarray:
        return np.asarray(Image.open(path).convert("L")) > 127

    records = []
    with Session(create_engine(Settings().database_url)) as session:
        for item in manifest["items"]:
            annotation = session.scalars(
                select(Annotation).where(Annotation.task_id == item["task_id"]).order_by(Annotation.created_at.desc())
            ).first()
            if annotation is None or annotation.prediction_id is None:
                records.append({"dataset": item["dataset"], "seconds": None, "annotated": False})
                continue
            prediction = session.get(Prediction, annotation.prediction_id)
            judgement = session.scalars(
                select(PredictionJudgement)
                .where(PredictionJudgement.prediction_id == prediction.id, PredictionJudgement.judge_name == "b0-stability")
                .order_by(PredictionJudgement.created_at.desc())
            ).first()
            truth = mask(benchmarks / item["ground_truth"])
            seconds = None if annotation.opened_at is None else (annotation.created_at - annotation.opened_at).total_seconds()
            records.append({
                "dataset": item["dataset"],
                "task_id": item["task_id"],
                "action": annotation.action,
                "seconds": seconds,
                "score": None if judgement is None else judgement.score,
                "pred_dice": dice(mask(data_root / prediction.mask_relative_path), truth),
                "human_dice": dice(mask(data_root / annotation.mask_relative_path), truth),
                "box": [prediction.x0, prediction.y0, prediction.x1, prediction.y1],
            })
    return records


def thresholds_from_calibration(confidence: Path) -> dict[str, dict[str, float | None]]:
    conf = _load("annotation_eval.analyze_confidence", EVAL / "analyze_confidence.py")
    cal = _load("annotation_eval.calibration_size", EVAL / "calibration_size.py")
    rows = conf.load(confidence)
    out = {"point": {}, "upper": {}}
    for dataset in conf.DATASETS:
        calib = [r for r in rows if r["dataset"] == dataset and conf.is_calibration(r["image"])]
        score = np.array([r["stability"] for r in calib])
        dice = np.array([r["dice"] for r in calib])
        out["point"][dataset] = conf.pick_threshold(score, dice)
        out["upper"][dataset] = cal.pick_threshold_upper(score, dice)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmarks", type=Path, default=Path("platform/data/benchmarks"))
    parser.add_argument("--data-root", type=Path, default=Path("platform/data"))
    parser.add_argument("--manifest", type=Path, default=Path("platform/data/benchmarks/timing_batch.json"))
    parser.add_argument("--confidence", type=Path, default=Path("platform/data/benchmarks/confidence.jsonl"))
    parser.add_argument("--raw", type=Path, default=Path("platform/data/benchmarks/timing_records.jsonl"))
    parser.add_argument("--table", type=Path, default=Path("docs/timing_table.md"))
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = load_records(manifest, args.benchmarks, args.data_root)
    thresholds = thresholds_from_calibration(args.confidence)
    summary = summarize(records, thresholds)
    text = table(summary, {"kvasir-seg": "内镜", "busi": "超声"},
                 {"point": "点估计门槛", "upper": "95% 上界门槛"})
    args.raw.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    args.table.parent.mkdir(parents=True, exist_ok=True)
    args.table.write_text(text, encoding="utf-8")
    sys.stdout.buffer.write(text.encode("utf-8"))


if __name__ == "__main__":
    main()
