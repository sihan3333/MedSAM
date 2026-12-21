"""Build the 60-image batch for the timing study.

Draws 40 Kvasir-SEG and 20 BUSI images (BUSI images without a lesion are not
candidates) from the half of the images that was never used to choose a
threshold, writes their ground-truth masks to files, and uploads them through
the business API into two projects, one per modality.

The projects get no judge threshold, so the task list shows no "review"
marks: the annotator cannot tell which images a strategy would have skipped.
Strategies are applied afterwards by summarize_timing.py. Images are uploaded
in random order under neutral names (BUSI file names reveal benign/malignant).

The manifest that links tasks to ground truth is for summarize_timing.py
only; do not open it before the annotation is finished.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

EVAL = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


conf = _load("annotation_eval.analyze_confidence", EVAL / "analyze_confidence.py")

SIZES = {"kvasir-seg": 40, "busi": 20}
PROJECTS = {
    "kvasir-seg": ("计时批次-内镜", "Kvasir-SEG 测试半边随机 40 张，计时研究用", "息肉"),
    "busi": ("计时批次-超声", "BUSI 测试半边随机 20 张（只含有病灶的图），计时研究用", "病灶"),
}
SEED = 20261221


def sample_batch(names_by_dataset: dict[str, list[str]], sizes: dict[str, int], seed: int) -> list[dict]:
    """Pick images from the test half of each dataset, then shuffle the upload order."""
    rng = np.random.default_rng(seed)
    batch = []
    for dataset, size in sizes.items():
        candidates = sorted(name for name in names_by_dataset[dataset] if not conf.is_calibration(name))
        if size > len(candidates):
            raise ValueError(f"{dataset}: need {size} test-half images, have {len(candidates)}")
        picked = rng.choice(candidates, size=size, replace=False).tolist()
        order = rng.permutation(size).tolist()
        for position, index in enumerate(order, 1):
            name = picked[index]
            batch.append({
                "dataset": dataset,
                "image": name,
                "upload_name": f"{position:02d}{Path(name).suffix.lower()}",
                "position": position,
            })
    return batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmarks", type=Path, default=Path("platform/data/benchmarks"))
    parser.add_argument("--app", default="http://127.0.0.1:8000")
    parser.add_argument("--manifest", type=Path, default=Path("platform/data/benchmarks/timing_batch.json"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true", help="sample and write ground truth, but upload nothing")
    args = parser.parse_args()

    if args.manifest.exists() and not args.dry_run:
        raise SystemExit(f"{args.manifest} already exists; a second batch would mix two studies")

    robust = _load("annotation_eval.box_robustness", EVAL / "box_robustness.py")
    cases = {dataset: robust.load_cases(args.benchmarks, dataset) for dataset in SIZES}
    by_name = {dataset: {path.name: (path, mask) for path, mask in found} for dataset, found in cases.items()}
    batch = sample_batch({dataset: list(names) for dataset, names in by_name.items()}, SIZES, args.seed)

    from PIL import Image

    truth_dir = args.benchmarks / "timing_batch" / "ground_truth"
    for item in batch:
        _, mask = by_name[item["dataset"]][item["image"]]
        out = truth_dir / item["dataset"] / f"{Path(item['image']).stem}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((np.asarray(mask) > 0).astype(np.uint8) * 255, mode="L").save(out)
        item["ground_truth"] = str(out.relative_to(args.benchmarks).as_posix())

    if args.dry_run:
        for item in batch:
            print(item["dataset"], item["position"], item["image"])
        return

    import httpx

    projects = {}
    for dataset, (name, description, label) in PROJECTS.items():
        project = httpx.post(f"{args.app}/api/projects",
                             json={"name": name, "description": description, "label_name": label})
        project.raise_for_status()
        projects[dataset] = project.json()["id"]
        items = sorted((i for i in batch if i["dataset"] == dataset), key=lambda i: i["position"])
        # one upload call keeps the order; the API stamps tasks in the order received
        files = []
        for item in items:
            path, _ = by_name[dataset][item["image"]]
            mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            files.append(("files", (item["upload_name"], path.read_bytes(), mime)))
        tasks = httpx.post(f"{args.app}/api/projects/{projects[dataset]}/images", files=files, timeout=120)
        tasks.raise_for_status()
        for item, task in zip(items, tasks.json()):
            assert task["filename"] == item["upload_name"]
            item["task_id"] = task["id"]
            item["width"], item["height"] = task["width"], task["height"]

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps({"seed": args.seed, "projects": projects, "items": batch},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
    sys.stdout.buffer.write(f"uploaded {len(batch)} images into {projects}\n".encode("utf-8"))


if __name__ == "__main__":
    main()
