import importlib.util
import sys
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parents[1] / "eval"
spec = importlib.util.spec_from_file_location("annotation_eval.summarize_timing", EVAL / "summarize_timing.py")
timing = importlib.util.module_from_spec(spec)
sys.modules["annotation_eval.summarize_timing"] = timing
spec.loader.exec_module(timing)


def rec(seconds, score, pred_dice, human_dice, dataset="kvasir-seg"):
    return {"dataset": dataset, "seconds": seconds, "score": score, "pred_dice": pred_dice, "human_dice": human_dice}


def test_over_ten_minutes_is_dropped_from_every_strategy():
    records = [rec(20, 0.95, 0.97, 0.97), rec(700, 0.95, 0.97, 0.97), rec(40, 0.70, 0.40, 0.92)]
    s = timing.summarize(records, {"point": {"kvasir-seg": 0.9}})
    assert s["dropped"]["over_10_min"] == 1
    g = s["groups"]["kvasir-seg"]
    assert g["S1"]["n"] == 2 and g["S2-point"]["n"] == 2


def test_s1_sums_all_s2_sums_only_reviewed():
    records = [rec(20, 0.95, 0.97, 0.97), rec(40, 0.70, 0.40, 0.92), rec(10, 0.93, 0.60, 0.95)]
    g = timing.summarize(records, {"point": {"kvasir-seg": 0.9}})["groups"]["kvasir-seg"]
    assert g["S1"]["total_seconds"] == 70 and g["S1"]["reviewed"] == 3
    assert g["S2-point"]["total_seconds"] == 40 and g["S2-point"]["auto"] == 2


def test_leak_counts_bad_masks_that_were_auto_accepted():
    records = [rec(20, 0.95, 0.97, 0.97), rec(40, 0.70, 0.40, 0.92), rec(10, 0.93, 0.60, 0.95)]
    g = timing.summarize(records, {"point": {"kvasir-seg": 0.9}})["groups"]["kvasir-seg"]
    # the 0.40 mask was reviewed; the 0.60 one slipped through
    assert g["S2-point"]["leaked"] == 1
    assert g["S2-point"]["leak_rate"] == pytest.approx(1 / 3)
    assert g["S1"]["leaked"] == 0
    assert g["bad_in_batch"] == 2


def test_final_dice_uses_model_mask_when_auto_and_human_mask_when_reviewed():
    records = [rec(20, 0.95, 0.60, 0.99), rec(40, 0.70, 0.40, 0.90)]
    g = timing.summarize(records, {"point": {"kvasir-seg": 0.9}})["groups"]["kvasir-seg"]
    assert g["S2-point"]["final_median_dice"] == pytest.approx((0.60 + 0.90) / 2)
    assert g["S1"]["final_median_dice"] == pytest.approx((0.99 + 0.90) / 2)


def test_missing_threshold_means_review_everything():
    records = [rec(20, 0.95, 0.97, 0.97)]
    g = timing.summarize(records, {"upper": {"kvasir-seg": None}})["groups"]["kvasir-seg"]
    assert g["S2-upper"]["auto"] == 0 and g["S2-upper"]["reviewed"] == 1


def test_unannotated_and_missing_open_time_are_counted_separately():
    records = [{"dataset": "busi", "seconds": None, "annotated": False}, rec(None, 0.9, 0.9, 0.9, "busi"),
               rec(12, 0.9, 0.9, 0.9, "busi")]
    s = timing.summarize(records, {"point": {"busi": 0.86}})
    assert s["dropped"]["not_annotated"] == 1 and s["dropped"]["no_opened_at"] == 1
    assert s["groups"]["busi"]["S1"]["n"] == 1
