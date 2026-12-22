import importlib.util
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

EVAL = Path(__file__).resolve().parents[1] / "eval"
spec = importlib.util.spec_from_file_location("annotation_eval.calibration_size", EVAL / "calibration_size.py")
cal = importlib.util.module_from_spec(spec)
sys.modules["annotation_eval.calibration_size"] = cal
spec.loader.exec_module(cal)


def synthetic_rows(n_images=400, boxes=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_images):
        name = f"img{i:04d}.png"
        for b in range(boxes):
            dice = float(np.clip(rng.beta(8, 2) - 0.1 * b, 0, 1))
            stability = float(np.clip(dice + rng.normal(0, 0.05), 0, 1))
            rows.append({"dataset": "kvasir-seg", "image": name, "setting": "tight" if b == 0 else "shift",
                         "level": b, "dice": dice, "stability": stability})
    return rows


def test_returns_one_result_per_repeat_and_is_reproducible():
    rows = synthetic_rows()
    a = cal.sample_thresholds(rows, n=50, repeats=20, seed=7)
    b = cal.sample_thresholds(rows, n=50, repeats=20, seed=7)
    assert len(a) == 20
    assert [r["threshold"] for r in a] == [r["threshold"] for r in b]


def test_samples_whole_images_from_calibration_half_only():
    rows = synthetic_rows()
    results = cal.sample_thresholds(rows, n=30, repeats=5, seed=1)
    for r in results:
        assert len(r["images"]) == 30
        assert all(zlib.crc32(name.encode("utf-8")) % 2 == 0 for name in r["images"])
        # every box of a sampled image goes in together
        assert r["calibration_rows"] == 30 * 3


def test_reports_on_full_test_half():
    rows = synthetic_rows()
    test_rows = sum(1 for row in rows if zlib.crc32(row["image"].encode("utf-8")) % 2 == 1)
    r = cal.sample_thresholds(rows, n=20, repeats=1, seed=3)[0]
    assert r["test"]["n"] == test_rows


def test_too_large_n_raises():
    rows = synthetic_rows(n_images=20)
    with pytest.raises(ValueError):
        cal.sample_thresholds(rows, n=50, repeats=1, seed=0)


def test_summary_counts_risk_overruns_and_missing_thresholds():
    results = [
        {"threshold": 0.9, "test": {"coverage": 0.4, "risk": 0.03}},
        {"threshold": 0.8, "test": {"coverage": 0.6, "risk": 0.07}},
        {"threshold": None, "test": {"coverage": 0.0, "risk": None}},
    ]
    s = cal.summarize(results)
    assert s["repeats"] == 3
    assert s["over_risk"] == 1
    assert s["no_threshold"] == 1
    assert s["median_coverage"] == pytest.approx(0.5)


def test_upper_bound_rule_is_stricter_than_point_rule():
    rng = np.random.default_rng(5)
    score = rng.random(400)
    dice = np.where(score + rng.normal(0, 0.15, 400) > 0.3, 0.95, 0.5)
    point = cal.conf.pick_threshold(score, dice)
    upper = cal.pick_threshold_upper(score, dice)
    assert point is not None and upper is not None
    assert upper >= point


def test_upper_bound_rule_refuses_tiny_sets():
    # five clean masks cannot show a bad rate below 5% with 95% confidence
    assert cal.pick_threshold_upper(np.array([0.9, 0.8, 0.7, 0.6, 0.5]), np.full(5, 0.95)) is None
