import importlib.util
import json
import sys
from pathlib import Path

import pytest

PLATFORM = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


compare_boxes = _load("annotation_train_compare_boxes", PLATFORM / "train" / "compare_box_robustness.py")
robust = _load("annotation_eval.box_robustness_only", PLATFORM / "eval" / "box_robustness.py")


def _rows(scores: dict[tuple[str, str, float], float]) -> dict:
    return {key: {"dice": dice, "box": [0, 0, 1, 1]} for key, dice in scores.items()}


def test_compare_pairs_the_same_image_and_box():
    old = _rows({("a", "tight", 0.0): 0.9, ("b", "tight", 0.0): 0.5, ("a", "expand", 40.0): 0.7, ("b", "expand", 40.0): 0.4})
    new = _rows({("a", "tight", 0.0): 0.8, ("b", "tight", 0.0): 0.9, ("a", "expand", 40.0): 0.9, ("b", "expand", 40.0): 0.6})
    tight, expand = compare_boxes.compare({"old": old, "new": new}, ["a", "b"])
    assert (tight["setting"], expand["setting"], expand["level"]) == ("tight", "expand", 40.0)
    assert expand["summary"]["old"]["below_pass"] == 2 and expand["summary"]["new"]["below_pass"] == 1
    assert expand["paired_vs_baseline"]["new"]["mean_change"] == pytest.approx(0.2)
    assert tight["paired_vs_baseline"]["new"]["worse_by_0.01"] == 1


def test_compare_refuses_missing_rows_and_different_boxes():
    old = _rows({("a", "tight", 0.0): 0.9, ("b", "tight", 0.0): 0.5})
    with pytest.raises(ValueError, match="expected 2"):
        compare_boxes.compare({"old": old, "new": _rows({("a", "tight", 0.0): 0.9})}, ["a", "b"])
    moved = _rows({("a", "tight", 0.0): 0.9, ("b", "tight", 0.0): 0.5})
    moved[("b", "tight", 0.0)]["box"] = [0, 0, 2, 2]
    with pytest.raises(ValueError, match="different box"):
        compare_boxes.compare({"old": old, "new": moved}, ["a", "b"])


def test_only_names_reads_holdout_report(tmp_path):
    path = tmp_path / "holdout.json"
    path.write_text(json.dumps({"records": [{"filename": "a.jpg"}, {"filename": "b.jpg"}]}), encoding="utf-8")
    assert robust.only_names(path) == {"a.jpg", "b.jpg"}
