"""Box-prompt robustness of MedSAM on Kvasir-SEG and BUSI.

Real annotators do not draw boxes that exactly touch the target. This script
starts from the tight bounding box of the ground-truth mask and perturbs it in
three ways, then records Dice against the ground truth for every box:

- expand: move every side outward by N pixels in the 1024 x 1024 model space
- shift:  translate the whole box by N pixels (1024 space) in one direction
          drawn once per image from a fixed seed
- shrink: move every side inward by a fraction of the box width / height,
          which cuts part of the target out of the box

MedSAM was trained with 0-20 px random jitter on each side (1024 space,
paper Methods), so expand/shift levels of 10 and 20 sit inside the training
range and 40 and 80 sit outside it.

All boxes are simulated from the ground truth, not drawn by people.

Each image is encoded once; the embedding is saved under --embeddings and
reused for every box, so re-running only pays the cheap decoder.
Results are appended to a JSONL file one row per (image, box) and the run can
be resumed: images whose rows are already complete are skipped.

Embeddings belong to one image encoder. Give each checkpoint with a different
encoder its own --embeddings folder and every checkpoint its own --output.
"""

import argparse
import importlib.util
import json
import math
import sys
import time
import zlib
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

EVAL = Path(__file__).resolve().parent
bench_spec = importlib.util.spec_from_file_location("annotation_eval.run_benchmark", EVAL / "run_benchmark.py")
bench = importlib.util.module_from_spec(bench_spec)
sys.modules["annotation_eval.run_benchmark"] = bench
bench_spec.loader.exec_module(bench)
segment = bench.segment
dice = bench.dice

SEED = 20261218
EXPAND_PX = [10, 20, 40, 80]
SHIFT_PX = [10, 20, 40, 80]
SHRINK_FRAC = [0.1, 0.2, 0.3]


def box_settings() -> list[tuple[str, float]]:
    settings = [("tight", 0)]
    settings += [("expand", px) for px in EXPAND_PX]
    settings += [("shift", px) for px in SHIFT_PX]
    settings += [("shrink", frac) for frac in SHRINK_FRAC]
    return settings


def shift_angle(image_name: str) -> float:
    """One fixed direction per image, independent of run order."""
    rng = np.random.default_rng([SEED, zlib.crc32(image_name.encode("utf-8"))])
    return float(rng.uniform(0, 2 * math.pi))


def perturb_box(tight: list[int], setting: str, level: float, width: int, height: int, angle: float) -> list[float]:
    """Return a box in original image pixels, clipped to the image."""
    x0, y0, x1, y1 = (float(v) for v in tight)
    sx, sy = width / 1024, height / 1024  # one 1024-space pixel in original pixels
    if setting == "expand":
        x0, y0, x1, y1 = x0 - level * sx, y0 - level * sy, x1 + level * sx, y1 + level * sy
    elif setting == "shift":
        dx, dy = level * math.cos(angle) * sx, level * math.sin(angle) * sy
        x0, y0, x1, y1 = x0 + dx, y0 + dy, x1 + dx, y1 + dy
    elif setting == "shrink":
        mx, my = (x1 - x0) * level, (y1 - y0) * level
        x0, y0, x1, y1 = x0 + mx, y0 + my, x1 - mx, y1 - my
    elif setting != "tight":
        raise ValueError(setting)
    x0, x1 = min(max(x0, 0.0), width), min(max(x1, 0.0), width)
    y0, y1 = min(max(y0, 0.0), height), min(max(y1, 0.0), height)
    if x1 - x0 < 1:
        x1 = min(x0 + 1, width)
        x0 = x1 - 1
    if y1 - y0 < 1:
        y1 = min(y0 + 1, height)
        y0 = y1 - 1
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


def load_rgb(path: Path) -> np.ndarray:
    """Same conversion as segment.segment_image."""
    image = np.array(Image.open(path))
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    return image[:, :, :3]


def embedding_for(image: np.ndarray, cache: Path):
    import torch

    if cache.exists():
        return torch.from_numpy(np.load(cache)), 0
    started = time.perf_counter()
    embedding = segment.encode_image(image)
    encode_ms = int((time.perf_counter() - started) * 1000)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, embedding.cpu().numpy())
    return embedding, encode_ms


def done_images(path: Path) -> set[str]:
    if not path.exists():
        return set()
    counts: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            counts[row["image"]] = counts.get(row["image"], 0) + 1
    return {name for name, n in counts.items() if n == len(box_settings())}


def load_cases(benchmarks: Path, name: str) -> list[tuple[Path, np.ndarray]]:
    if name == "kvasir-seg":
        return [(image, bench.foreground(mask)) for image, mask in bench.kvasir_pairs(benchmarks)]
    if name == "busi":
        cases, _empty = bench.busi_from_parquet(benchmarks / "busi.parquet")
        return cases
    raise ValueError(name)


def only_names(path: Path) -> set[str]:
    """Image names listed in a report written by train/evaluate_holdout.py."""
    return {record["filename"] for record in json.loads(path.read_text(encoding="utf-8"))["records"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmarks", type=Path, default=Path("platform/data/benchmarks"))
    parser.add_argument("--checkpoint", type=Path, default=Path("work_dir/MedSAM/medsam_vit_b.pth"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--datasets", nargs="+", default=["kvasir-seg", "busi"])
    parser.add_argument("--limit", type=int, default=0, help="first N images per dataset; 0 means all")
    parser.add_argument("--only", type=Path, help="holdout_comparison.json; keep only the images it lists")
    parser.add_argument("--embeddings", type=Path, default=Path("platform/data/benchmarks/embeddings"))
    parser.add_argument("--output", type=Path, default=Path("platform/data/benchmarks/box_robustness.jsonl"))
    args = parser.parse_args()

    segment.load_model(args.checkpoint, args.device)
    finished = done_images(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        cases = load_cases(args.benchmarks, name)
        if args.only:
            wanted = only_names(args.only)
            cases = [case for case in cases if case[0].name in wanted]
        selected = cases if args.limit == 0 else cases[: args.limit]
        for index, (image_path, truth) in enumerate(selected, 1):
            if image_path.name in finished:
                continue
            image = load_rgb(image_path)
            height, width = image.shape[:2]
            tight = bench.bounding_box(truth)
            embedding, encode_ms = embedding_for(image, args.embeddings / name / f"{image_path.stem}.npy")
            angle = shift_angle(image_path.name)
            rows = []
            for setting, level in box_settings():
                box = perturb_box(tight, setting, level, width, height, angle)
                started = time.perf_counter()
                prediction = segment.decode_mask(embedding, box, height, width) > 0
                rows.append({
                    "dataset": name,
                    "image": image_path.name,
                    "setting": setting,
                    "level": level,
                    "box": box,
                    "tight_box": tight,
                    "dice": dice(prediction, truth),
                    "decode_ms": int((time.perf_counter() - started) * 1000),
                    "encode_ms": encode_ms,
                    "width": width,
                    "height": height,
                    "run_date": date.today().isoformat(),
                    "seed": SEED,
                })
            with args.output.open("a", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            tight_dice = rows[0]["dice"]
            print(f"{name} {index}/{len(selected)} {image_path.name} tight={tight_dice:.4f} encode_ms={encode_ms}", flush=True)


if __name__ == "__main__":
    main()
