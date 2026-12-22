import importlib.util
import sys
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "eval" / "choose_judge_effort.py"
spec = importlib.util.spec_from_file_location("annotation_eval.choose_judge_effort", PATH)
choose = importlib.util.module_from_spec(spec)
sys.modules["annotation_eval.choose_judge_effort"] = choose
spec.loader.exec_module(choose)

TRUTH = [{"id": f"c{i}", "split": "calibration" if i < 4 else "test", "b0_accept": i == 3, "dataset": "busi",
          "dice": 0.9 if i % 2 else 0.2} for i in range(8)]


def rows(effort, ids, score):
    return [{"id": i, "arm": arm, "effort": effort, "score": score(i)} for i in ids for arm in ("L1", "L2")]


def test_uses_only_judged_calibration_cases():
    # c0 and c2 are bad, c1 is good; c3 was already accepted; c4..c7 are test cases with misleading scores.
    data = rows("high", ["c0", "c1", "c2"], {"c0": 10, "c1": 90, "c2": 20}.get) + rows("high", ["c4", "c5"], lambda i: 0)
    assert choose.calibration_auroc(TRUTH, data, "high") == {("busi", "L1"): 1.0, ("busi", "L2"): 1.0}


def test_refuses_incomplete_runs():
    with pytest.raises(SystemExit, match="no reply yet"):
        choose.calibration_auroc(TRUTH, rows("high", ["c0"], lambda i: 5), "high")
