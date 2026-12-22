import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

EVAL = Path(__file__).resolve().parents[1] / "eval"


def load(name):
    full = f"annotation_eval.{name}"
    spec = importlib.util.spec_from_file_location(full, EVAL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


build = load("build_judge_cases")
run = load("run_llm_judge")
analyze = load("analyze_llm_judge")

CASE = {"id": "c0001", "split": "calibration", "stability": 0.812, "components": 2,
        "largest_share": 0.95, "area_ratio": 0.6, "sides_touched": 3}


def reply(text='{"main_problem": "none", "score": 83}', stop="end_turn", tokens=(1000, 500)):
    return SimpleNamespace(
        stop_reason=stop, model=run.MODEL, content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]))


# --- building cases ---

def test_one_box_per_image_and_independent_of_row_order():
    rows = [{"dataset": "busi", "image": f"{i}.png", "setting": s, "level": 0, "stability": 0.5}
            for i in range(30) for s in ("tight", "expand", "shift", "shrink")]
    picked = build.pick_one_box_per_image(rows)
    assert len(picked) == 30 and len({r["image"] for r in picked}) == 30
    assert build.pick_one_box_per_image(rows[::-1]) == picked
    assert len({r["setting"] for r in picked}) == 4


def test_shape_features():
    mask = np.zeros((100, 100), np.uint8)
    mask[20:60, 20:60] = 255  # touches the left and top of the box
    mask[70:80, 70:80] = 255
    f = build.shape_features(mask, [20, 20, 90, 90])
    assert f == {"components": 2, "largest_share": round(1600 / 1700, 3),
                 "area_ratio": round(1700 / 4900, 3), "sides_touched": 2}
    assert build.shape_features(np.zeros((5, 5)), [0, 0, 5, 5])["components"] == 0


def test_render_left_panel_is_untouched_and_right_has_outline_and_box():
    image = np.full((200, 200, 3), 90, np.uint8)
    mask = np.zeros((200, 200), np.uint8)
    mask[80:120, 80:120] = 255
    out = np.array(build.render(image, mask, [70, 70, 130, 130]))
    panel = (out.shape[1] - build.GAP) // 2
    assert (out[:, :panel] == 90).all()
    right = out[:, panel + build.GAP:].reshape(-1, 3)
    assert (right == [0, 255, 0]).all(1).any() and (right == [255, 255, 0]).all(1).any()


# --- what the model is told ---

def test_l1_gets_no_numbers_and_neither_arm_gets_answers():
    leaky = {**CASE, "dataset": "busi", "image": "benign (1).png", "dice": 0.4321, "setting": "shrink"}
    l1, l2 = (json.dumps(run.request_params(leaky, arm, b"jpeg", "medium")) for arm in run.ARMS)
    assert "0.812" not in l1 and "0.812" in l2
    for text in (l1, l2):
        for secret in ("busi", "benign", "0.4321", "shrink", "calibration"):
            assert secret not in text


# --- reading replies ---

def test_good_reply():
    row = run.parse_message(reply())
    assert row["score"] == 83 and row["main_problem"] == "none"


@pytest.mark.parametrize("message", [
    reply(stop="refusal"), reply(stop="schema_enforcement_failed"), reply(stop="max_tokens"),
    reply(text="not json"), reply(text='{"main_problem": "none"}'), reply(text='{"main_problem": "none", "score": 101}'),
    reply(text='{"main_problem": "none", "score": true}'), reply(text='{"main_problem": "other", "score": 50}'),
])
def test_unusable_reply_has_no_score_but_is_still_paid_for(message):
    row = run.stamp("c1", "L1", "medium", run.parse_message(message), batch=False)
    assert row["score"] is None and row["usd"] == pytest.approx(0.014)


# --- money ---

def test_batch_is_half_price():
    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000}
    assert run.usd(usage, batch=False) == pytest.approx(6.0)
    assert run.usd(usage, batch=True) == pytest.approx(3.0)


class FakeBatches:
    def __init__(self):
        self.sent = []

    def create(self, requests):
        self.sent.append(requests)
        return SimpleNamespace(id=f"batch{len(self.sent)}")

    def retrieve(self, batch_id):
        return SimpleNamespace(id=batch_id, processing_status="ended", request_counts=SimpleNamespace(processing=0))

    def results(self, batch_id):
        for i, request in enumerate(self.sent[int(batch_id[5:]) - 1]):
            ok = i != 0  # the first call of every batch expires
            yield SimpleNamespace(custom_id=request["custom_id"], result=SimpleNamespace(
                type="succeeded" if ok else "expired", message=reply() if ok else None))


@pytest.fixture
def judge_root(tmp_path):
    (tmp_path / "pictures").mkdir()
    cases = [{**CASE, "id": f"c{i:04d}", "split": "calibration" if i < 3 else "test"} for i in range(6)]
    for case in cases:
        (tmp_path / "pictures" / f"{case['id']}.jpg").write_bytes(b"x" * 300)
    run.append_jsonl(tmp_path / "cases.jsonl", cases)
    return tmp_path


def fake_client():
    batches = FakeBatches()
    calls = []

    def create(**params):
        calls.append(params)
        return reply()

    return SimpleNamespace(messages=SimpleNamespace(create=create, batches=batches)), calls, batches


def test_submit_needs_a_measured_price(judge_root):
    client, _, batches = fake_client()
    with pytest.raises(SystemExit, match="trial"):
        run.submit(client, judge_root, "test", "medium", 30)
    run.trial(client, judge_root, 2, "medium", 30)
    with pytest.raises(SystemExit, match="trial"):  # another effort has another price
        run.submit(client, judge_root, "test", "high", 30)
    assert not batches.sent


def test_full_flow_never_repeats_a_paid_call_and_retries_failures(judge_root):
    client, calls, batches = fake_client()
    run.trial(client, judge_root, 2, "medium", 30)
    assert len(calls) == 4  # two cases, two arms
    run.trial(client, judge_root, 2, "medium", 30)
    assert len(calls) == 4
    run.submit(client, judge_root, "calibration", "medium", 30)
    assert sum(len(b) for b in batches.sent) == 2  # the third calibration case; no test case goes out
    run.submit(client, judge_root, "test", "medium", 30)
    run.submit(client, judge_root, "test", "medium", 30)  # still running: nothing new goes out
    assert sum(len(b) for b in batches.sent) == 8
    assert run.spent(judge_root)[1] > 0
    run.collect(client, judge_root)
    assert run.spent(judge_root)[1] == 0
    left = run.pending(judge_root, run.read_jsonl(judge_root / "cases.jsonl"), list(run.ARMS), "medium")
    assert len(left) == len(batches.sent)  # only the expired ones


def test_trial_uses_calibration_cases_only(judge_root):
    client, _, _ = fake_client()
    run.trial(client, judge_root, 99, "medium", 30)
    assert {r["id"] for r in run.read_jsonl(judge_root / "scores.jsonl")} == {"c0000", "c0001", "c0002"}


def test_over_budget_sends_nothing(judge_root):
    client, calls, batches = fake_client()
    with pytest.raises(SystemExit, match="budget"):
        run.trial(client, judge_root, 2, "medium", 0.01)
    assert not calls
    run.trial(client, judge_root, 2, "medium", 30)
    with pytest.raises(SystemExit, match="budget"):
        run.submit(client, judge_root, "test", "medium", 0.08)
    assert not batches.sent


def test_chunks_respect_the_limit():
    assert run.chunks([4, 4, 4, 20, 1], lambda x: x, 10) == [[4, 4], [4], [20], [1]]


# --- analysis ---

def test_threshold_takes_tied_scores_as_a_group():
    # 30 good at 90; at 80 there are 10 good and 5 bad, listed good first.
    score = np.array([90.0] * 30 + [80.0] * 15)
    dice = np.array([0.9] * 30 + [0.9] * 10 + [0.1] * 5)
    assert analyze.pick_threshold(score, dice) == 90.0
    assert analyze.conf.pick_threshold(score, dice) == 80.0  # the untied rule would let 5 bad ones through


def test_threshold_never_accepts_missing_replies():
    assert analyze.pick_threshold(np.array([-1.0, -1.0]), np.array([0.9, 0.9])) is None


def synthetic_truth(n=600, seed=0):
    rng = np.random.default_rng(seed)
    dice = rng.uniform(0.3, 1.0, n)
    return [{"id": f"c{i}", "split": "calibration" if i % 2 else "test", "dataset": "busi", "dice": float(d),
             "b0_accept": bool(d > 0.95), "stability": float(np.clip(d + rng.normal(0, 0.3), 0, 1)), "components": 1,
             "largest_share": 1.0, "area_ratio": 0.7, "sides_touched": 2} for i, d in enumerate(dice)]


def test_a_perfect_judge_rescues_almost_all_good_masks_and_a_silent_one_none():
    truth = synthetic_truth()
    replies = {(t["id"], "L1"): round(t["dice"] * 100) for t in truth} | {(t["id"], "L2"): None for t in truth}
    r = analyze.analyze_dataset(truth, replies, ["L1", "L2"])
    perfect, silent = r["judges"]["L1"], r["judges"]["L2"]
    assert perfect["auroc"] > 0.99 and perfect["rescued"] >= 0.95 * r["good_in_judged_test"]
    assert silent["rescued"] == 0 and silent["coverage"] == r["base_accept"] / r["n_test"]
    assert "Opus" in analyze.report({"busi": r})


def test_reason_check_counts_only_rejected_test_cases_with_a_known_bad_box():
    base = {"split": "test", "b0_accept": False, "setting": "shrink", "level": 0.1}
    truth = [{**base, "id": "a"}, {**base, "id": "b"}, {**base, "id": "c", "split": "calibration"},
             {**base, "id": "d", "b0_accept": True}, {**base, "id": "e", "setting": "expand", "level": 80},
             {**base, "id": "f", "setting": "expand", "level": 10}]
    reasons = {"a": "box_cuts_off_target", "b": "none", "c": "none", "d": "none", "e": "mask_includes_background", "f": "none"}
    assert analyze.reason_check(truth, reasons) == {"shrink": (1, 2), "expand": (1, 1)}


def test_logistic_learns_the_direction():
    x = np.random.default_rng(0).normal(size=(200, 2))
    score = analyze.fit_logistic(x, x[:, 0] > 0)
    assert score(np.array([[2.0, 0.0]]))[0] > 0.9 > 0.1 > score(np.array([[-2.0, 0.0]]))[0]
