import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

TRAIN = Path(__file__).parents[1] / "train"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, TRAIN / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


data = _load("annotation_train_data", "data.py")
import_gold = _load("annotation_train_import_gold", "import_gold.py")
evaluate = _load("annotation_train_evaluate", "evaluate_holdout.py")


def _export(tmp_path: Path, count: int) -> Path:
    for folder in ("images", "masks"):
        (tmp_path / folder).mkdir()
    lines = []
    for index in range(count):
        task_id = f"{index:08d}-0000-0000-0000-000000000000"
        Image.new("RGB", (40, 30), color=(index, 50, 90)).save(tmp_path / "images" / f"{task_id}.png")
        mask = np.zeros((30, 40), dtype=np.uint8)
        mask[5:20, 10:30] = 255
        Image.fromarray(mask).save(tmp_path / "masks" / f"m{index}.png")
        lines.append(
            json.dumps(
                {
                    "task_id": task_id,
                    "filename": f"{index}.png",
                    "image": f"images/{task_id}.png",
                    "mask": f"masks/m{index}.png",
                    "box": None,
                    "action": "edit",
                    "dice": None,
                    "model_version": None,
                }
            )
        )
    (tmp_path / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


def test_three_way_split_is_disjoint_and_complete(tmp_path):
    samples = data.read_samples(_export(tmp_path, 50))
    train, val, holdout = data.three_way_split(samples, 0.2, 0.1)
    assert (len(train), len(val), len(holdout)) == (36, 4, 10)
    ids = [set(s.task_id for s in part) for part in (train, val, holdout)]
    assert ids[0].isdisjoint(ids[1]) and ids[0].isdisjoint(ids[2]) and ids[1].isdisjoint(ids[2])
    assert set().union(*ids) == {s.task_id for s in samples}


def test_holdout_matches_the_original_split_rule(tmp_path):
    export = _export(tmp_path, 50)
    _, _, holdout = data.three_way_split(data.read_samples(export), 0.2, 0.1)
    _, original = data.split.split_records(data.split.read_manifest(export), 0.2)
    assert [s.task_id for s in holdout] == [r["task_id"] for r in original]


def test_old_manifest_without_paths_is_refused(tmp_path):
    (tmp_path / "manifest.jsonl").write_text(json.dumps({"task_id": "a", "filename": "a.png"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        data.read_samples(tmp_path)


def test_preprocessing_matches_inference_shapes(tmp_path):
    sample = data.read_samples(_export(tmp_path, 1))[0]
    image, mask = data.CachedLoader(tmp_path / "cache").load(sample)
    again, mask_again = data.CachedLoader(tmp_path / "cache").load(sample)
    assert image.shape == (1024, 1024, 3) and image.dtype == np.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
    assert mask.shape == (1024, 1024) and set(np.unique(mask)) <= {0, 1}
    np.testing.assert_array_equal(image, again)
    np.testing.assert_array_equal(mask, mask_again)


def test_jitter_box_widens_but_stays_inside():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[2:50, 60:99] = 1
    tight = data.bounding_box(mask)
    rng = np.random.default_rng(0)
    for _ in range(200):
        x0, y0, x1, y1 = data.jitter_box(mask, 20, rng)
        assert 0 <= x0 <= tight[0] and 0 <= y0 <= tight[1]
        assert tight[2] <= x1 <= 100 and tight[3] <= y1 <= 100
    assert data.jitter_box(mask, 0, rng) == tight


def test_gold_mask_is_binarized(tmp_path):
    noisy = np.zeros((10, 10), dtype=np.uint8)
    noisy[2:8, 2:8] = 250
    noisy[0, 0] = 30  # JPEG ringing outside the target
    path = tmp_path / "mask.jpg"
    Image.fromarray(noisy).save(path)
    result = np.array(Image.open(io.BytesIO(import_gold.gold_mask_png(path))))
    assert set(np.unique(result)) <= {0, 255}
    assert result[0, 0] == 0 and result[4, 4] == 255


def test_paired_summary_counts_moves():
    before = [0.5, 0.9, 0.95, 0.7]
    after = [0.85, 0.9, 0.78, 0.75]
    result = evaluate.paired(before, after, rounds=200)
    assert result["low_baseline_count"] == 2
    assert result["low_baseline_now_pass"] == 1
    assert result["newly_below_pass"] == 1
    assert result["better_by_0.01"] == 2 and result["worse_by_0.01"] == 1
    assert result["ci95"][0] <= result["mean_change"] <= result["ci95"][1]
    assert evaluate.summarize(before)["below_pass"] == 2


def test_dice_loss_is_low_for_a_confident_match():
    torch = pytest.importorskip("torch")
    finetune = _load("annotation_train_finetune", "finetune.py")
    target = torch.zeros(1, 1, 8, 8)
    target[..., 2:6, 2:6] = 1
    good = finetune.dice_loss(target * 20 - 10, target)
    bad = finetune.dice_loss(-(target * 20 - 10), target)
    assert good.item() < 0.01 and bad.item() > 0.9
