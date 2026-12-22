"""Experiment 2: choose the judge's effort level on the calibration half only.

Rule, fixed before any calibration batch was read: average the AUROC over the
two datasets and the two arms, and use the level with the higher average on the
test half. Test cases are dropped before anything is computed.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

EVAL = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("annotation_eval.analyze_llm_judge", EVAL / "analyze_llm_judge.py")
judge = importlib.util.module_from_spec(spec)
sys.modules["annotation_eval.analyze_llm_judge"] = judge
spec.loader.exec_module(judge)
conf = judge.conf


def calibration_auroc(truth: list[dict], rows: list[dict], effort: str) -> dict[tuple[str, str], float]:
    """AUROC per (dataset, arm); refuses to compare incomplete runs."""
    cases = [t for t in truth if t["split"] == "calibration" and not t["b0_accept"]]
    out = {}
    for arm in ("L1", "L2"):
        score = {r["id"]: r["score"] for r in rows if (r["arm"], r["effort"]) == (arm, effort)}
        missing = [c["id"] for c in cases if c["id"] not in score]
        if missing:
            raise SystemExit(f"{effort} {arm}: {len(missing)} calibration cases have no reply yet")
        for dataset in sorted({c["dataset"] for c in cases}):
            group = [c for c in cases if c["dataset"] == dataset]
            values = np.array([judge.NO_REPLY if score[c["id"]] is None else float(score[c["id"]]) for c in group])
            out[(dataset, arm)] = conf.auroc(values, np.array([c["dice"] < conf.FAIL for c in group]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("platform/data/benchmarks/llm_judge"))
    parser.add_argument("--efforts", nargs="+", default=["medium", "high"])
    args = parser.parse_args()
    truth, rows = conf.load(args.root / "truth.jsonl"), conf.load(args.root / "scores.jsonl")
    average = {}
    for effort in args.efforts:
        table = calibration_auroc(truth, rows, effort)
        average[effort] = float(np.mean(list(table.values())))
        print(effort, "mean %.4f |" % average[effort], ", ".join(f"{d} {a} {v:.3f}" for (d, a), v in table.items()))
    for dataset in conf.DATASETS:
        group = [t for t in truth if t["dataset"] == dataset and t["split"] == "calibration" and not t["b0_accept"]]
        value = conf.auroc(np.array([t["stability"] for t in group]), np.array([t["dice"] < conf.FAIL for t in group]))
        print(f"for reference, stability score on {dataset}: {value:.3f}")
    print("use:", max(average, key=average.get))


if __name__ == "__main__":
    main()
