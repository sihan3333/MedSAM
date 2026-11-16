import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "annotation_train_split", Path(__file__).parents[1] / "train" / "split.py"
)
split = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split)


def test_holdout_keeps_one_record_for_training():
    records = [{"task_id": str(index)} for index in range(5)]
    train, holdout = split.split_records(records, 0.2)
    assert len(holdout) == 1
    assert len(train) == 4
    assert set(record["task_id"] for record in train).isdisjoint(record["task_id"] for record in holdout)
