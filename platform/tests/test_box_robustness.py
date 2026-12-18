import importlib.util
import sys
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "eval" / "box_robustness.py"
spec = importlib.util.spec_from_file_location("annotation_eval.box_robustness", PATH)
robust = importlib.util.module_from_spec(spec)
sys.modules["annotation_eval.box_robustness"] = robust
spec.loader.exec_module(robust)

TIGHT = [100, 200, 300, 400]


def test_tight_box_is_unchanged():
    assert robust.perturb_box(TIGHT, "tight", 0, 1024, 1024, 0.0) == [100, 200, 300, 400]


def test_expand_is_measured_in_1024_space():
    assert robust.perturb_box(TIGHT, "expand", 20, 1024, 1024, 0.0) == [80, 180, 320, 420]
    # A 2048-wide image: 20 px in model space is 40 px in the original.
    assert robust.perturb_box(TIGHT, "expand", 20, 2048, 1024, 0.0) == [60, 180, 340, 420]


def test_shift_keeps_box_size():
    box = robust.perturb_box(TIGHT, "shift", 40, 1024, 1024, 0.0)
    assert box == [140, 200, 340, 400]
    box = robust.perturb_box(TIGHT, "shift", 40, 1024, 1024, 3.141592653589793 / 2)
    assert box[0] == pytest.approx(100) and box[1] == pytest.approx(240)


def test_shrink_cuts_a_fraction_of_each_side():
    assert robust.perturb_box(TIGHT, "shrink", 0.1, 1024, 1024, 0.0) == [120, 220, 280, 380]


def test_boxes_are_clipped_to_the_image():
    assert robust.perturb_box([0, 0, 50, 50], "expand", 80, 1024, 1024, 0.0) == [0, 0, 130, 130]


def test_shift_direction_is_fixed_per_image():
    assert robust.shift_angle("a.png") == robust.shift_angle("a.png")
    assert robust.shift_angle("a.png") != robust.shift_angle("b.png")


def test_every_image_gets_twelve_boxes():
    settings = robust.box_settings()
    assert len(settings) == 12
    assert settings[0] == ("tight", 0)
