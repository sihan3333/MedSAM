import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

INFER = Path(__file__).resolve().parents[1] / "infer"
spec = importlib.util.spec_from_file_location("annotation_infer.segment", INFER / "segment.py")
segment = importlib.util.module_from_spec(spec)
sys.modules["annotation_infer.segment"] = segment
spec.loader.exec_module(segment)


def save_grayscale(path: Path, width: int, height: int) -> None:
    Image.new("L", (width, height), color=20).save(path)


def rectangle_mask(height: int, width: int, box: list[int]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = 255
    return mask


def test_infer_writes_mask_and_converts_grayscale(tmp_path, monkeypatch):
    seen = {}

    def fake_model(image_tensor, box):
        seen["channels"] = image_tensor.shape[1]
        return rectangle_mask(image_tensor.shape[-2], image_tensor.shape[-1], box)

    monkeypatch.setattr(segment, "predict_mask", fake_model)
    image = tmp_path / "gray.png"
    save_grayscale(image, 8, 6)
    result = segment.segment_image(image, [1, 1, 4, 5], tmp_path / "mask.png", tmp_path / "unused.pth", "cpu")
    mask = Image.open(tmp_path / "mask.png")
    assert seen["channels"] == 3
    assert mask.size == (8, 6) and mask.mode == "L"
    assert mask.getpixel((2, 2)) == 255 and mask.getpixel((0, 0)) == 0
    assert result.width == 8 and result.height == 6 and result.latency_ms >= 0


@pytest.mark.real_infer
def test_real_demo_infer(tmp_path):
    checkpoint = Path("work_dir/MedSAM/medsam_vit_b.pth")
    image = Path("assets/img_demo.png")
    if not checkpoint.exists() or not image.exists():
        pytest.skip("MedSAM checkpoint or demo image is not in this worktree")
    output = tmp_path / "mask.png"
    result = segment.segment_image(image, [95, 255, 190, 350], output, checkpoint, "cpu")
    mask = np.array(Image.open(output))
    assert mask.shape[:2] == (result.height, result.width)
    assert int(mask.sum()) > 0
