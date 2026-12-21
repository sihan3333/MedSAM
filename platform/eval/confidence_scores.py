"""Collect MedSAM's confidence signals for every box in box_robustness.jsonl.

For each (image, box) row already scored by box_robustness.py, decode the
same box again from the cached embedding and record two signals:

- predicted_iou: the mask decoder's own IoU estimate. MedSAM's training loss
  ignores this head (train_one_gpu.py discards it), so it is SAM's original
  head running on MedSAM's features.
- stability: IoU between the masks thresholded one logit above and below the
  decision boundary, as in SAM's automatic mask generator. Needs no training.

Dice is recomputed and must match the box_robustness row; a mismatch stops
the run. Only images whose embedding is cached are processed, and the run can
be resumed.
"""

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EVAL = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("annotation_eval.box_robustness", EVAL / "box_robustness.py")
robust = importlib.util.module_from_spec(spec)
sys.modules["annotation_eval.box_robustness"] = robust
spec.loader.exec_module(robust)
segment = robust.segment
dice = robust.dice


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmarks", type=Path, default=Path("platform/data/benchmarks"))
    parser.add_argument("--checkpoint", type=Path, default=Path("work_dir/MedSAM/medsam_vit_b.pth"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--boxes", type=Path, default=Path("platform/data/benchmarks/box_robustness.jsonl"))
    parser.add_argument("--embeddings", type=Path, default=Path("platform/data/benchmarks/embeddings"))
    parser.add_argument("--output", type=Path, default=Path("platform/data/benchmarks/confidence.jsonl"))
    args = parser.parse_args()

    import torch

    segment.load_model(args.checkpoint, args.device)
    per_image = defaultdict(list)
    for line in args.boxes.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # last line may still be written by a running box_robustness.py
        per_image[(row["dataset"], row["image"])].append(row)
    done = set()
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["dataset"], row["image"]))

    for dataset in sorted({d for d, _ in per_image}):
        truths = {path.name: mask for path, mask in robust.load_cases(args.benchmarks, dataset)}
        names = [name for d, name in per_image if d == dataset]
        for index, name in enumerate(names, 1):
            rows = per_image[(dataset, name)]
            cache = args.embeddings / dataset / f"{Path(name).stem}.npy"
            if (dataset, name) in done or len(rows) != len(robust.box_settings()) or not cache.exists():
                continue
            embedding = torch.from_numpy(np.load(cache))
            truth = truths[name]
            out = []
            for row in rows:
                result = segment.decode_with_scores(embedding, row["box"], row["height"], row["width"])
                recomputed = dice(result.mask > 0, truth)
                if abs(recomputed - row["dice"]) > 1e-9:
                    raise SystemExit(f"Dice mismatch for {dataset}/{name} {row['setting']} {row['level']}: {recomputed} vs {row['dice']}")
                out.append({
                    "dataset": dataset,
                    "image": name,
                    "setting": row["setting"],
                    "level": row["level"],
                    "dice": row["dice"],
                    "predicted_iou": result.predicted_iou,
                    "stability": result.stability,
                })
            with args.output.open("a", encoding="utf-8") as handle:
                for row in out:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{dataset} {index}/{len(names)} {name}", flush=True)


if __name__ == "__main__":
    main()
