"""Run MedSAM on public segmentation datasets.

The prompt box is the bounding rectangle of the ground-truth mask.
Dice therefore measures outline quality after a person has already indicated
where the target is. It is not a detection score.
"""

import argparse
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

APP = Path(__file__).resolve().parents[1] / "app"
INFER = Path(__file__).resolve().parents[1] / "infer"
app_spec = importlib.util.spec_from_file_location(
    "annotation_app", APP / "__init__.py", submodule_search_locations=[str(APP)]
)
app_module = importlib.util.module_from_spec(app_spec)
sys.modules["annotation_app"] = app_module
app_spec.loader.exec_module(app_module)
infer_spec = importlib.util.spec_from_file_location("annotation_infer.segment", INFER / "segment.py")
segment = importlib.util.module_from_spec(infer_spec)
sys.modules["annotation_infer.segment"] = segment
infer_spec.loader.exec_module(segment)

from annotation_app.dice import dice


def foreground(source) -> np.ndarray:
    image = source if isinstance(source, Image.Image) else Image.open(source)
    array = np.array(image)
    if array.ndim == 3:
        array = array.max(axis=2)
    return array > 127


def bounding_box(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def kvasir_pairs(root: Path) -> list[tuple[Path, Path]]:
    images = root / "Kvasir-SEG" / "images"
    masks = root / "Kvasir-SEG" / "masks"
    pairs = []
    for image in sorted(images.glob("*")):
        mask = masks / f"{image.stem}.jpg"
        if not mask.exists():
            mask = masks / f"{image.stem}.png"
        if mask.exists():
            pairs.append((image, mask))
    return pairs


def busi_from_parquet(path: Path) -> tuple[list[tuple[Path, np.ndarray]], list[str]]:
    import io
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    paired = []
    empty = []
    image_dir = path.parent / "busi_images"
    image_dir.mkdir(exist_ok=True)
    for row in table.to_pylist():
        image_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
        mask_bytes = row["mask"]["bytes"] if isinstance(row["mask"], dict) else row["mask"]
        image_path = image_dir / f"{row['image_id']}.png"
        if not image_path.exists():
            image_path.write_bytes(image_bytes)
        mask = foreground(Image.open(io.BytesIO(mask_bytes)))
        if bounding_box(mask) is None:
            empty.append(row["image_id"])
            continue
        paired.append((image_path, mask))
    return paired, empty


def evaluate_case(image: Path, mask: np.ndarray, output: Path, checkpoint: Path, device: str) -> dict:
    box = bounding_box(mask)
    if box is None:
        return {"image": image.name, "status": "no_foreground"}
    result = segment.segment_image(image, box, output, checkpoint, device)
    prediction = np.array(Image.open(output)) > 0
    return {
        "image": image.name,
        "status": "ok",
        "box": box,
        "dice": dice(prediction, mask),
        "latency_ms": result.latency_ms,
    }


def summarize(records: list[dict]) -> dict:
    ok = [record for record in records if record["status"] == "ok"]
    scores = sorted(record["dice"] for record in ok)
    times = sorted(record["latency_ms"] for record in ok)
    failures = [record for record in records if record["status"] != "ok"]

    def median(values: list[float]) -> float | None:
        if not values:
            return None
        mid = len(values) // 2
        if len(values) % 2:
            return values[mid]
        return (values[mid - 1] + values[mid]) / 2

    return {
        "count": len(records),
        "ok": len(ok),
        "failed": len(failures),
        "median_dice": median(scores),
        "mean_dice": None if not scores else sum(scores) / len(scores),
        "median_latency_ms": median(times),
        "failures": failures[:5],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", type=Path, default=Path("platform/data/benchmarks"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--datasets", nargs="+", default=["kvasir-seg", "busi"])
    parser.add_argument("--limit", type=int, default=0, help="0 means every available image")
    parser.add_argument("--output", type=Path, default=Path("platform/data/benchmarks/results.json"))
    args = parser.parse_args()
    datasets = {"kvasir-seg": [(image, foreground(mask)) for image, mask in kvasir_pairs(args.benchmarks)]}
    busi_empty: list[str] = []
    parquet = args.benchmarks / "busi.parquet"
    if "busi" in args.datasets and parquet.exists() and parquet.stat().st_size > 1_000_000:
        busi_cases, busi_empty = busi_from_parquet(parquet)
        datasets["busi"] = busi_cases
    selected_names = [name for name in args.datasets if name in datasets]
    report = {"downloaded_on": date.today().isoformat(), "full_set": args.limit == 0, "datasets": {}}
    for name in selected_names:
        cases = datasets[name]
        selected = cases if args.limit == 0 else cases[: args.limit]
        records = []
        for image, mask in selected:
            output = args.output.parent / "predictions" / name / f"{image.stem}.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            records.append(evaluate_case(image, mask, output, args.checkpoint, args.device))
            print(name, records[-1]["image"], records[-1].get("dice"), records[-1].get("latency_ms"), flush=True)
            progress = args.output.with_suffix(f".{name}.jsonl")
            progress.parent.mkdir(parents=True, exist_ok=True)
            with progress.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(records[-1], ensure_ascii=False) + "\n")
        summary = summarize(records)
        summary["available"] = len(cases)
        summary["evaluated"] = len(selected)
        if name == "busi":
            summary["images_without_target"] = len(busi_empty)
        report["datasets"][name] = {"summary": summary, "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({name: item["summary"] for name, item in report["datasets"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
