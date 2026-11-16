import json
from pathlib import Path


def read_manifest(export_dir: Path) -> list[dict]:
    lines = (export_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def split_records(records: list[dict], holdout_ratio: float = 0.2) -> tuple[list[dict], list[dict]]:
    ordered = sorted(records, key=lambda record: record["task_id"])
    if len(ordered) < 2:
        return ordered, []
    holdout_count = max(1, round(len(ordered) * holdout_ratio))
    holdout_count = min(holdout_count, len(ordered) - 1)
    return ordered[:-holdout_count], ordered[-holdout_count:]
