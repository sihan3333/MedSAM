"""Compare checkpoints on the holdout set that fine-tuning never saw.

Every checkpoint gets the same holdout images and the same prompt: the tight
bounding rectangle of the annotation mask, in original image pixels. The mask
is produced by the inference service's own function (``infer/segment.py``),
so the numbers describe what the platform would show an annotator.

Dice here means "how well the outline fits once a person has boxed the
target". It is not a detection score.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("annotation_train_data", _HERE / "data.py")
data = importlib.util.module_from_spec(_spec)
sys.modules["annotation_train_data"] = data
_spec.loader.exec_module(data)
_seg_spec = importlib.util.spec_from_file_location("annotation_infer.segment", _HERE.parent / "infer" / "segment.py")
segment = importlib.util.module_from_spec(_seg_spec)
sys.modules["annotation_infer.segment"] = segment
_seg_spec.loader.exec_module(segment)

PASS = 0.80


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def summarize(scores: list[float]) -> dict:
    return {
        "count": len(scores),
        "median_dice": median(scores),
        "mean_dice": None if not scores else float(np.mean(scores)),
        "below_pass": sum(score < PASS for score in scores),
    }


def paired(before: list[float], after: list[float], seed: int = 0, rounds: int = 10000) -> dict:
    """Mean per-image change with a bootstrap 95% interval, plus how many images moved."""
    diff = np.asarray(after) - np.asarray(before)
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(rounds, len(diff)), replace=True).mean(axis=1)
    low_baseline = [index for index, score in enumerate(before) if score < PASS]
    return {
        "mean_change": float(diff.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "better_by_0.01": int((diff > 0.01).sum()),
        "worse_by_0.01": int((diff < -0.01).sum()),
        "low_baseline_count": len(low_baseline),
        "low_baseline_mean_before": None if not low_baseline else float(np.mean([before[i] for i in low_baseline])),
        "low_baseline_mean_after": None if not low_baseline else float(np.mean([after[i] for i in low_baseline])),
        "low_baseline_now_pass": sum(after[i] >= PASS for i in low_baseline),
        "newly_below_pass": sum(before[i] >= PASS and after[i] < PASS for i in range(len(before))),
    }


def holdout_samples(export_dir: Path, split_file: Path) -> list:
    wanted = json.loads(split_file.read_text(encoding="utf-8"))["holdout"]
    by_id = {sample.task_id: sample for sample in data.read_samples(export_dir)}
    return [by_id[task_id] for task_id in wanted]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True, help="the .split.json written by finetune.py")
    parser.add_argument("--baseline", type=Path, required=True, help="medsam_vit_b.pth")
    parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 means the whole holdout set")
    args = parser.parse_args()

    samples = holdout_samples(args.export, args.split)
    if args.limit:
        samples = samples[: args.limit]
    scratch = args.output.parent / "holdout_predictions"
    checkpoints = [args.baseline, *args.candidates]
    scores: dict[str, list[float]] = {}
    records = [{"task_id": sample.task_id, "filename": sample.filename} for sample in samples]
    for checkpoint in checkpoints:
        name = checkpoint.name
        scores[name] = []
        for record, sample in zip(records, samples):
            mask = np.array(Image.open(sample.mask).convert("L")) > 127
            box = data.bounding_box(mask)
            output = scratch / checkpoint.stem / f"{sample.task_id}.png"
            result = segment.segment_image(sample.image, box, output, checkpoint, args.device)
            score = data.dice(np.array(Image.open(output)) > 0, mask)
            record.setdefault("box", box)
            record[name] = score
            record[f"{name}:latency_ms"] = result.latency_ms
            scores[name].append(score)
            print(name, sample.filename, round(score, 4), flush=True)

    base = args.baseline.name
    report = {
        "holdout_count": len(samples),
        "prompt": "tight bounding box of the annotation mask",
        "annotations": "Kvasir-SEG ground truth loaded as simulated annotator edits",
        "summary": {name: summarize(values) for name, values in scores.items()},
        "paired_vs_baseline": {
            candidate.name: paired(scores[base], scores[candidate.name]) for candidate in args.candidates
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("summary", "paired_vs_baseline")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
