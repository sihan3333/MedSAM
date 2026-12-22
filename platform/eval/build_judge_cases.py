"""Experiment 2: build the cases a multimodal judge looks at.

The free stability score (B0) already auto-accepts part of the masks. The judge
only sees what B0 would send to a person, and the question is how many of those
can be rescued. So:

- every benchmark image gets ONE of the 12 simulated boxes, drawn with a fixed
  seed, so cases are independent of each other;
- cases at or above the published B0 threshold are kept in truth.jsonl (they
  count towards the final auto-accept rate) but are never rendered;
- the rest are rendered: original crop on the left, the same crop with the mask
  outline (green) and the prompt box (yellow) on the right.

What the judge may see (cases.jsonl, pictures) and what it may not (truth.jsonl:
Dice, dataset, file name, box setting) are written to separate files, and the
runner only opens the first.
"""

import argparse
import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

EVAL = Path(__file__).resolve().parent


def _load(name: str):
    full = f"annotation_eval.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, EVAL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


conf = _load("analyze_confidence")

SEED = 20261222
# docs/confidence_routing_table.md, all 12 boxes, chosen on the calibration half.
B0_THRESHOLD = {"kvasir-seg": 0.898, "busi": 0.859}
PANEL = 430
GAP = 10


def pick_one_box_per_image(rows: list[dict], seed: int = SEED) -> list[dict]:
    """One box setting per image; depends only on the seed and the file name."""
    per_image: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        per_image.setdefault((row["dataset"], row["image"]), []).append(row)
    picked = []
    for (dataset, image), group in sorted(per_image.items()):
        group = sorted(group, key=lambda r: (r["setting"], r["level"]))
        rng = np.random.default_rng([seed, zlib.crc32(f"{dataset}/{image}".encode("utf-8"))])
        picked.append(group[int(rng.integers(len(group)))])
    return picked


def shape_features(mask: np.ndarray, box: list[float]) -> dict:
    """Numbers an annotation tool can compute on site, without ground truth."""
    mask = mask > 0
    height, width = mask.shape
    x0, y0, x1, y1 = box
    area = int(mask.sum())
    box_area = max((x1 - x0) * (y1 - y0), 1.0)
    if area == 0:
        return {"components": 0, "largest_share": 0.0, "area_ratio": 0.0, "sides_touched": 0}
    labels, count = ndimage.label(mask)
    largest = int(np.bincount(labels.ravel())[1:].max())
    ys, xs = np.nonzero(mask)
    # A side counts as touched within 2% of the box size (at least 1 px).
    tx, ty = max(1.0, 0.02 * (x1 - x0)), max(1.0, 0.02 * (y1 - y0))
    sides = [xs.min() <= x0 + tx, xs.max() + 1 >= x1 - tx, ys.min() <= y0 + ty, ys.max() + 1 >= y1 - ty]
    return {
        "components": int(count),
        "largest_share": round(largest / area, 3),
        "area_ratio": round(area / box_area, 3),
        "sides_touched": int(sum(bool(s) for s in sides)),
    }


def render(image: np.ndarray, mask: np.ndarray, box: list[float]) -> Image.Image:
    """Original crop | crop with mask outline and box. The crop is centred on the box."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0)
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, side * 1.25
    crop = (int(max(0, cx - half)), int(max(0, cy - half)),
            int(min(width, np.ceil(cx + half))), int(min(height, np.ceil(cy + half))))
    scale = PANEL / max(crop[2] - crop[0], crop[3] - crop[1])
    size = (max(1, round((crop[2] - crop[0]) * scale)), max(1, round((crop[3] - crop[1]) * scale)))
    left = Image.fromarray(image.astype(np.uint8)).crop(crop).resize(size, Image.LANCZOS)
    big = np.array(Image.fromarray((mask > 0).astype(np.uint8) * 255).crop(crop).resize(size, Image.BILINEAR)) > 127
    outline = big & ~ndimage.binary_erosion(big, iterations=2)
    painted = np.array(left).copy()
    painted[outline] = [0, 255, 0]
    right = Image.fromarray(painted)
    ImageDraw.Draw(right).rectangle(
        [(x0 - crop[0]) * scale, (y0 - crop[1]) * scale, (x1 - crop[0]) * scale - 1, (y1 - crop[1]) * scale - 1],
        outline=(255, 255, 0),
    )
    canvas = Image.new("RGB", (size[0] * 2 + GAP, size[1]), "white")
    canvas.paste(left, (0, 0))
    canvas.paste(right, (size[0] + GAP, 0))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmarks", type=Path, default=Path("platform/data/benchmarks"))
    parser.add_argument("--checkpoint", type=Path, default=Path("work_dir/MedSAM/medsam_vit_b.pth"))
    parser.add_argument("--output", type=Path, default=Path("platform/data/benchmarks/llm_judge"))
    args = parser.parse_args()
    if (args.output / "cases.jsonl").exists():
        raise SystemExit(f"{args.output / 'cases.jsonl'} already exists; scores may refer to it, so it is not overwritten")

    import torch

    robust = _load("box_robustness")
    segment = robust.segment
    picked = pick_one_box_per_image(conf.load(args.benchmarks / "confidence.jsonl"))
    key = lambda r: (r["dataset"], r["image"], r["setting"], r["level"])
    boxes = {key(r): r for r in conf.load(args.benchmarks / "box_robustness.jsonl")}
    order = np.random.default_rng(SEED).permutation(len(picked))  # ids must not reveal the dataset
    segment.load_model(args.checkpoint, "cpu")
    paths = {(d, p.name): p for d in B0_THRESHOLD for p, _ in robust.load_cases(args.benchmarks, d)}
    (args.output / "pictures").mkdir(parents=True, exist_ok=True)

    cases, truth = [], []
    for number, index in enumerate(order, 1):
        row = picked[index]
        case_id = f"c{number:04d}"
        to_judge = row["stability"] < B0_THRESHOLD[row["dataset"]]
        split = "calibration" if conf.is_calibration(row["image"]) else "test"
        entry = {"id": case_id, "split": split, "b0_accept": not to_judge,
                 **{k: row[k] for k in ("dataset", "image", "setting", "level", "dice", "stability")}}
        if to_judge:
            geometry = boxes[key(row)]
            image = robust.load_rgb(paths[(row["dataset"], row["image"])])
            cache = args.benchmarks / "embeddings" / row["dataset"] / f"{Path(row['image']).stem}.npy"
            result = segment.decode_with_scores(
                torch.from_numpy(np.load(cache)), geometry["box"], image.shape[0], image.shape[1])
            if abs(result.stability - row["stability"]) > 1e-6:
                raise SystemExit(f"{case_id}: stability {result.stability} does not match the stored {row['stability']}")
            features = shape_features(result.mask, geometry["box"])
            entry.update(features)
            render(image, result.mask, geometry["box"]).save(
                args.output / "pictures" / f"{case_id}.jpg", quality=95, subsampling=0)  # PNGs would add up to over 1 GB
            cases.append({"id": case_id, "split": split, "stability": round(row["stability"], 3), **features})
        truth.append(entry)
    for name, rows in [("truth.jsonl", truth), ("cases.jsonl", cases)]:
        (args.output / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(picked)} images, {len(cases)} for the judge "
          f"({sum(c['split'] == 'calibration' for c in cases)} calibration / {sum(c['split'] == 'test' for c in cases)} test)")


if __name__ == "__main__":
    main()
