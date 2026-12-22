import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "eval" / "analyze_confidence.py"
spec = importlib.util.spec_from_file_location("annotation_eval.analyze_confidence", PATH)
conf = importlib.util.module_from_spec(spec)
sys.modules["annotation_eval.analyze_confidence"] = conf
spec.loader.exec_module(conf)


def brute_auroc(score, bad):
    pairs = [(g, b) for g in score[~bad] for b in score[bad]]
    return sum(1.0 if g > b else 0.5 if g == b else 0.0 for g, b in pairs) / len(pairs)


def test_auroc_matches_pairwise_count_with_ties():
    rng = np.random.default_rng(0)
    score = rng.integers(0, 5, size=40).astype(float)
    bad = rng.random(40) < 0.3
    assert conf.auroc(score, bad) == pytest.approx(brute_auroc(score, bad))


def test_auroc_is_none_without_both_classes():
    assert conf.auroc(np.array([0.1, 0.2]), np.array([False, False])) is None


def test_threshold_keeps_risk_under_target():
    # 20 good masks with high scores, then 1 bad, then 19 more good, then bad ones.
    score = np.linspace(1.0, 0.0, 60)
    dice = np.full(60, 0.95)
    dice[20] = 0.5
    dice[40:] = 0.3
    t = conf.pick_threshold(score, dice)
    accepted = score >= t
    assert (dice[accepted] < conf.FAIL).mean() <= conf.TARGET_RISK
    # 41 accepted holds 2 bad (4.9%); a 42nd would make it 3/42 (7.1%).
    assert accepted.sum() == 41


def test_route_counts():
    score = np.array([0.9, 0.8, 0.7, 0.2])
    dice = np.array([0.95, 0.5, 0.9, 0.4])
    r = conf.route(score, dice, 0.7)
    assert r["coverage"] == 0.75
    assert r["risk"] == pytest.approx(1 / 3)
    assert r["bad_caught"] == 0.5


def test_spearman_of_monotone_data_is_one():
    x = np.array([1.0, 2.0, 3.0, 10.0])
    assert conf.spearman(x, x ** 3) == pytest.approx(1.0)
