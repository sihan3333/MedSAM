"""Experiment 2: does a multimodal judge rescue masks the free signal sends to a person?

Routing under test, per dataset: auto-accept when the stability score passes the
published B0 threshold, OR when the second judge's score passes its own
threshold. The second threshold is chosen on calibration cases only: the lowest
score at which at most TARGET_RISK of the rescued masks are bad. Everything
reported comes from the test half.

Second judges compared:
- B1: a logistic regression on the stability score and four shape numbers. Free.
  Without it, a win for L2 could just mean "the numbers were useful".
- L1: the model sees the picture. L2: the picture plus the same numbers as B1.

A case with no usable reply counts as "send to a person".

Two checks were added after the test results were seen, and the report says so:
how far the free signal gets when its own threshold is simply relaxed, and
whether the reasons the model gives fit how the box was really made.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import beta

EVAL = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("annotation_eval.analyze_confidence", EVAL / "analyze_confidence.py")
conf = importlib.util.module_from_spec(spec)
sys.modules["annotation_eval.analyze_confidence"] = conf
spec.loader.exec_module(conf)

FEATURES = ("stability", "components", "largest_share", "area_ratio", "sides_touched")
JUDGES = {"B0": "稳定性分数（免费）", "B1": "数字特征回归（免费）", "L1": "Opus 5.6 只看图", "L2": "Opus 5.6 看图加数字"}
NO_REPLY = -1.0
SEED = 20261222
BOOTSTRAP = 2000


def pick_threshold(score: np.ndarray, dice: np.ndarray) -> float | None:
    """Like analyze_confidence.pick_threshold, but tied scores pass or fail together.

    A model gives the same integer to many cases. Accepting "score >= t" takes the
    whole group at t, so the risk may only be read at the end of each group.
    """
    order = np.argsort(-score, kind="stable")
    ranked = score[order]
    risk = np.cumsum(dice[order] < conf.FAIL) / np.arange(1, len(ranked) + 1)
    group_end = np.append(ranked[1:] != ranked[:-1], True)
    ok = np.nonzero((risk <= conf.TARGET_RISK) & group_end & (ranked > NO_REPLY))[0]
    return float(ranked[ok.max()]) if len(ok) else None


def fit_logistic(x: np.ndarray, good: np.ndarray, penalty: float = 1.0):
    """Return a scoring function: probability that the mask is good."""
    mean, std = x.mean(0), x.std(0)
    std = np.where(std == 0, 1.0, std)
    design = np.c_[np.ones(len(x)), (x - mean) / std]
    sign = np.where(good, 1.0, -1.0)

    def loss(w):
        margin = sign * (design @ w)
        gradient = -(design * (sign / (1 + np.exp(np.clip(margin, -500, 500))))[:, None]).sum(0)
        gradient[1:] += penalty * w[1:]
        return np.logaddexp(0, -margin).sum() + penalty / 2 * (w[1:] ** 2).sum(), gradient

    w = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B").x
    return lambda new: 1 / (1 + np.exp(-(np.c_[np.ones(len(new)), (new - mean) / std] @ w)))


def b1_scores(cases: list[dict]) -> np.ndarray:
    """Test cases: fitted on all calibration cases. Calibration cases: 5-fold out-of-fold,
    so the threshold is not chosen on scores the regression has already fitted."""
    x = np.array([[float(c[f]) for f in FEATURES] for c in cases])
    good = np.array([c["dice"] >= conf.FAIL for c in cases])
    calib = np.nonzero([c["split"] == "calibration" for c in cases])[0]
    test = np.nonzero([c["split"] == "test" for c in cases])[0]
    out = np.zeros(len(cases))
    out[test] = fit_logistic(x[calib], good[calib])(x[test])
    fold = np.random.default_rng(SEED).permutation(len(calib)) % 5
    for k in range(5):
        train, held = calib[fold != k], calib[fold == k]
        out[held] = fit_logistic(x[train], good[train])(x[held])
    return out


def upper_bound(bad: int, n: int) -> float:
    """One-sided 95% Clopper-Pearson upper bound."""
    return 1.0 if n == 0 or bad == n else float(beta.ppf(0.95, bad + 1, n - bad))


def interval(values: list[float]) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def analyze_dataset(truth: list[dict], replies: dict[tuple[str, str], float | None], arms: list[str]) -> dict:
    judged = [t for t in truth if not t["b0_accept"]]
    calib = np.array([c["split"] == "calibration" for c in judged])
    dice = np.array([c["dice"] for c in judged])
    scores = {"B0": np.array([c["stability"] for c in judged]), "B1": b1_scores(judged)}
    for arm in arms:
        values = [replies.get((c["id"], arm)) for c in judged]
        scores[arm] = np.array([NO_REPLY if v is None else float(v) for v in values])

    test_all = [t for t in truth if t["split"] == "test"]
    n_test = len(test_all)
    base_accept = sum(t["b0_accept"] for t in test_all)
    base_bad = sum(t["b0_accept"] and t["dice"] < conf.FAIL for t in test_all)
    test_dice = dice[~calib]
    bad = test_dice < conf.FAIL
    draws = np.random.default_rng(SEED).integers(0, len(bad), size=(BOOTSTRAP, len(bad)))

    out = {"n_test": n_test, "n_judged_test": int((~calib).sum()), "n_judged_calibration": int(calib.sum()),
           "good_in_judged_test": int((~bad).sum()), "base_accept": base_accept, "base_bad": base_bad, "judges": {}}
    boot = {}
    for name, score in scores.items():
        test_score = score[~calib]
        boot[name] = np.array([a if (a := conf.auroc(test_score[d], bad[d])) is not None else np.nan for d in draws])
        entry = {"auroc": conf.auroc(test_score, bad), "auroc_ci": interval(boot[name][~np.isnan(boot[name])]),
                 "distinct_scores": len(np.unique(test_score))}
        if name != "B0":  # B0 has already spent its 5% risk; it is the baseline, not a rescuer
            t = pick_threshold(score[calib], dice[calib])
            rescued = np.zeros(len(bad), bool) if t is None else test_score >= t
            n_rescued, n_bad = int(rescued.sum()), int((rescued & bad).sum())
            entry |= {"threshold": t, "rescued": n_rescued, "rescued_bad": n_bad,
                      "rescued_bad_upper": upper_bound(n_bad, n_rescued),
                      "coverage": (base_accept + n_rescued) / n_test,
                      "coverage_gain": n_rescued / n_test,
                      "coverage_gain_ci": interval([rescued[d].sum() / n_test for d in draws]),
                      "risk": (base_bad + n_bad) / max(base_accept + n_rescued, 1)}
        out["judges"][name] = entry
    for left, right in [("L1", "B0"), ("L2", "B0"), ("L2", "B1"), ("L2", "L1")]:
        if left in boot and right in boot:
            diff = boot[left] - boot[right]
            out.setdefault("auroc_difference", {})[f"{left}-{right}"] = {
                "value": out["judges"][left]["auroc"] - out["judges"][right]["auroc"],
                "ci": interval(diff[~np.isnan(diff)])}
    return out


def relaxed_b0(truth: list[dict]) -> dict:
    """The free signal alone, threshold re-chosen on this sample's calibration half (5% total risk)."""
    column = lambda split, key: np.array([t[key] for t in truth if t["split"] == split])
    threshold = pick_threshold(column("calibration", "stability"), column("calibration", "dice"))
    return conf.route(column("test", "stability"), column("test", "dice"), threshold)


# What a correct reason looks like when the box is known to be wrong.
EXPECTED_REASONS = {"shrink": ("框画小", {"box_cuts_off_target", "mask_misses_part"}),
                    "expand": ("框每边大 80 px", {"mask_includes_background"})}


def reason_check(truth: list[dict], reasons: dict[str, str | None]) -> dict[str, tuple[int, int]]:
    """(matching reasons, cases) among rejected test cases with a clearly wrong box."""
    out = {}
    for setting, (_, expected) in EXPECTED_REASONS.items():
        ids = [t["id"] for t in truth if t["split"] == "test" and not t["b0_accept"] and t["setting"] == setting
               and (setting != "expand" or t["level"] == 80)]
        out[setting] = (sum(reasons.get(i) in expected for i in ids), len(ids))
    return out


def pct(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def report(results: dict[str, dict]) -> str:
    lines = [f"以下全部是测试半边的结果；第二道判官的门槛只在定门槛半边上选（捞回的结果里不合格 ≤ {conf.TARGET_RISK:.0%}）。",
             "每张图只随机取 12 种模拟框中的一种。方括号是 95% 自助法区间。", ""]
    for dataset, r in results.items():
        lines += [f"### {conf.DATASETS[dataset]}", "",
                  f"测试图 {r['n_test']} 张；稳定性分数已放行 {r['base_accept']} 张（{pct(r['base_accept'] / r['n_test'])}），"
                  f"其中不合格 {r['base_bad']} 张。其余 {r['n_judged_test']} 张交给第二道判官，里面有 {r['good_in_judged_test']} 张其实合格。", "",
                  "| 第二道判官 | AUROC（只算被拦下的） | 捞回 | 捞回中不合格（95% 上界） | 总自动通过 | 比只用稳定性分数多 | 总不合格率 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, j in r["judges"].items():
            auc = f"{j['auroc']:.3f} [{j['auroc_ci'][0]:.3f}, {j['auroc_ci'][1]:.3f}]"
            if name == "B0":
                lines.append(f"| 无（{JUDGES[name]}） | {auc} | — | — | {pct(r['base_accept'] / r['n_test'])} | — | "
                             f"{pct(r['base_bad'] / max(r['base_accept'], 1))} |")
                continue
            low, high = j["coverage_gain_ci"]
            lines.append(f"| {JUDGES[name]} | {auc} | {j['rescued']} | {j['rescued_bad']}（{pct(j['rescued_bad_upper'])}） | "
                         f"{pct(j['coverage'])} | +{pct(j['coverage_gain'])} [{pct(low)}, {pct(high)}] | {pct(j['risk'])} |")
        if "auroc_difference" in r:
            lines += ["", "AUROC 之差：" + "；".join(
                f"{k} = {v['value']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]" for k, v in r["auroc_difference"].items())]
        if "relaxed_b0" in r:
            b = r["relaxed_b0"]
            lines += ["", f"事后检查：不用第二道判官，只在这批样本上重定稳定性分数的门槛为 {b['threshold']:.3f}，"
                          f"总自动通过 {pct(b['coverage'])}，不合格率 {pct(b['risk'])}。"]
        for arm, checks in r.get("reasons", {}).items():
            lines += ["", f"事后检查：{JUDGES[arm]}给出的原因和框的真实问题相符：" + "；".join(
                f"{EXPECTED_REASONS[s][0]} {hit}/{n}" for s, (hit, n) in checks.items()) + "。"]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("platform/data/benchmarks/llm_judge"))
    parser.add_argument("--effort", default="medium", help="which runs of run_llm_judge.py to read")
    parser.add_argument("--output", type=Path, default=None, help="write the markdown report here")
    args = parser.parse_args()
    truth = conf.load(args.root / "truth.jsonl")
    path = args.root / "scores.jsonl"
    rows = [r for r in (conf.load(path) if path.exists() else []) if r["effort"] == args.effort]
    replies = {(r["id"], r["arm"]): r["score"] for r in rows}
    judged = {t["id"] for t in truth if not t["b0_accept"]}
    arms = []
    for arm in ("L1", "L2"):
        missing = len(judged - {i for i, a in replies if a == arm})
        if missing:
            print(f"{arm}: {missing} of {len(judged)} cases have no reply yet, so this arm is left out")
        else:
            arms.append(arm)
    results = {d: analyze_dataset([t for t in truth if t["dataset"] == d], replies, arms) for d in conf.DATASETS}
    for dataset, r in results.items():
        group = [t for t in truth if t["dataset"] == dataset]
        r["relaxed_b0"] = relaxed_b0(group)
        r["reasons"] = {arm: reason_check(group, {x["id"]: x["main_problem"] for x in rows if x["arm"] == arm}) for arm in arms}
    (args.root / "analysis.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    text = report(results)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
