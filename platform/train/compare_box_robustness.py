"""Compare fine-tuned weights with the original ones when the box is drawn badly.

Reads the per-box rows written by ``eval/box_robustness.py`` for each
checkpoint and compares them on the holdout images only. Every checkpoint must
have been given exactly the same boxes; the script stops if one was not.

All boxes are simulated from the ground truth, not drawn by people.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "annotation_train_evaluate_holdout", Path(__file__).resolve().parent / "evaluate_holdout.py"
)
holdout = importlib.util.module_from_spec(_spec)
sys.modules["annotation_train_evaluate_holdout"] = holdout
_spec.loader.exec_module(holdout)

Key = tuple[str, str, float]


def read_rows(path: Path, images: set[str]) -> dict[Key, dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["dataset"] == "kvasir-seg" and row["image"] in images:
            rows[(row["image"], row["setting"], float(row["level"]))] = row
    return rows


def compare(runs: dict[str, dict[Key, dict]], images: list[str]) -> list[dict]:
    """One entry per box setting. The first run is the baseline."""
    names = list(runs)
    base = runs[names[0]]
    settings = list(dict.fromkeys((setting, level) for _, setting, level in base))
    expected = {(image, setting, level) for image in images for setting, level in settings}
    for name, rows in runs.items():
        if set(rows) != expected:
            raise ValueError(f"{name}: {len(rows)} rows, expected {len(expected)}")
        for key in expected:
            if rows[key]["box"] != base[key]["box"]:
                raise ValueError(f"{name}: different box for {key}")

    report = []
    for setting, level in settings:
        scores = {name: [rows[(image, setting, level)]["dice"] for image in images] for name, rows in runs.items()}
        entry = {
            "setting": setting,
            "level": level,
            "summary": {name: holdout.summarize(values) for name, values in scores.items()},
            "paired_vs_baseline": {name: holdout.paired(scores[names[0]], scores[name]) for name in names[1:]},
        }
        if len(names) == 3:
            entry["last_minus_second"] = holdout.paired(scores[names[1]], scores[names[2]])
        report.append(entry)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--holdout", type=Path, required=True, help="holdout_comparison.json")
    parser.add_argument("--run", nargs=2, action="append", metavar=("NAME", "JSONL"), required=True,
                        help="repeat per checkpoint; the first one is the baseline")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = json.loads(args.holdout.read_text(encoding="utf-8"))["records"]
    images = [record["filename"] for record in records]
    runs = {name: read_rows(Path(path), set(images)) for name, path in args.run}
    report = compare(runs, images)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("| box | " + " | ".join(f"{name} mean / <0.80" for name in runs) + " | change vs baseline (95% CI), worse >0.01 |")
    print("|---" * (len(runs) + 2) + "|")
    for entry in report:
        cells = [f"{s['mean_dice']:.3f} / {s['below_pass']}" for s in entry["summary"].values()]
        changes = "; ".join(
            f"{name} {p['mean_change']:+.3f} ({p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}), {p['worse_by_0.01']}"
            for name, p in entry["paired_vs_baseline"].items()
        )
        print(f"| {entry['setting']} {entry['level']:g} | " + " | ".join(cells) + f" | {changes} |")


if __name__ == "__main__":
    main()
