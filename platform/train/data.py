"""Read a platform export and turn it into MedSAM training samples.

Preprocessing matches the inference service (``infer/segment.py``): resize to
1024 x 1024 with skimage order 3, then min-max scale to [0, 1]. The box comes
from the mask's bounding rectangle, widened by 0-``shift`` pixels on each side
in 1024 space, like the official ``train_one_gpu.py``.
"""

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

_SPLIT = Path(__file__).with_name("split.py")
_spec = importlib.util.spec_from_file_location("annotation_train_split", _SPLIT)
split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(split)

SIZE = 1024


@dataclass
class Sample:
    task_id: str
    filename: str
    image: Path
    mask: Path


def read_samples(export_dir: Path) -> list[Sample]:
    samples = []
    for record in split.read_manifest(export_dir):
        if "image" not in record or "mask" not in record:
            raise ValueError("导出清单缺少 image / mask 字段，请用新版平台重新导出。")
        samples.append(
            Sample(record["task_id"], record["filename"], export_dir / record["image"], export_dir / record["mask"])
        )
    return samples


def three_way_split(
    samples: list[Sample], holdout_ratio: float = 0.2, val_ratio: float = 0.1
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Holdout first (same rule as split.py), then a validation slice from the rest.

    The holdout set is only for the final before/after comparison. The
    validation set picks the epoch, so the holdout never influences training.
    """
    by_id = {sample.task_id: sample for sample in samples}
    records = [{"task_id": sample.task_id} for sample in samples]
    rest, holdout = split.split_records(records, holdout_ratio)
    train, val = split.split_records(rest, val_ratio)
    pick = lambda chosen: [by_id[record["task_id"]] for record in chosen]  # noqa: E731
    return pick(train), pick(val), pick(holdout)


def resize_image_1024(path: Path) -> np.ndarray:
    """H x W x 3 uint8 -> 1024 x 1024 x 3 uint8, as the inference service does."""
    from skimage import transform

    image = np.array(Image.open(path))
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    image = image[:, :, :3]
    return transform.resize(image, (SIZE, SIZE), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)


def normalize(resized: np.ndarray) -> np.ndarray:
    scaled = (resized - resized.min()) / np.clip(resized.max() - resized.min(), a_min=1e-8, a_max=None)
    return scaled.astype(np.float32)


def load_image_1024(path: Path) -> np.ndarray:
    """1024 x 1024 x 3 float32 in [0, 1]."""
    return normalize(resize_image_1024(path))


def load_mask_1024(path: Path) -> np.ndarray:
    mask = np.array(Image.open(path).convert("L").resize((SIZE, SIZE), Image.NEAREST))
    return (mask > 127).astype(np.uint8)


def dice(prediction: np.ndarray, truth: np.ndarray) -> float:
    predicted, target = np.asarray(prediction) > 0, np.asarray(truth) > 0
    total = int(predicted.sum()) + int(target.sum())
    if total == 0:
        return 1.0
    return 2 * int(np.logical_and(predicted, target).sum()) / total


def bounding_box(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def jitter_box(mask: np.ndarray, shift: int, rng: np.random.Generator) -> list[int]:
    box = bounding_box(mask)
    if box is None:
        raise ValueError("mask has no foreground")
    height, width = mask.shape
    x0, y0, x1, y1 = box
    if shift > 0:
        x0 = max(0, x0 - int(rng.integers(0, shift + 1)))
        y0 = max(0, y0 - int(rng.integers(0, shift + 1)))
        x1 = min(width, x1 + int(rng.integers(0, shift + 1)))
        y1 = min(height, y1 + int(rng.integers(0, shift + 1)))
    return [x0, y0, x1, y1]


class CachedLoader:
    """Preprocess each sample once; keep uint8 copies on disk if a cache dir is given."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def load(self, sample: Sample) -> tuple[np.ndarray, np.ndarray]:
        if self.cache_dir is None:
            return load_image_1024(sample.image), load_mask_1024(sample.mask)
        image_file = self.cache_dir / f"{sample.task_id}.img.npy"
        mask_file = self.cache_dir / f"{sample.task_id}.mask.npy"
        if image_file.exists() and mask_file.exists():
            return normalize(np.load(image_file)), np.load(mask_file)
        resized, mask = resize_image_1024(sample.image), load_mask_1024(sample.mask)
        np.save(image_file, resized)
        np.save(mask_file, mask)
        return normalize(resized), mask


def make_dataset(samples: list[Sample], loader: CachedLoader, shift: int, seed: int):
    import torch
    from torch.utils.data import Dataset

    class ExportDataset(Dataset):
        def __len__(self) -> int:
            return len(samples)

        def __getitem__(self, index: int):
            image, mask = loader.load(samples[index])
            rng = np.random.default_rng((seed, index, torch.randint(0, 2**31 - 1, (1,)).item()))
            box = jitter_box(mask, shift, rng)
            return (
                torch.from_numpy(np.transpose(image, (2, 0, 1)).copy()),
                torch.from_numpy(mask[None].astype(np.float32)),
                torch.tensor(box, dtype=torch.float32),
            )

    return ExportDataset()


def write_split(path: Path, train: list[Sample], val: list[Sample], holdout: list[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "train": [sample.task_id for sample in train],
                "val": [sample.task_id for sample in val],
                "holdout": [sample.task_id for sample in holdout],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
