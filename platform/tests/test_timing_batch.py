import importlib.util
import sys
import zlib
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parents[1] / "eval"
spec = importlib.util.spec_from_file_location("annotation_eval.build_timing_batch", EVAL / "build_timing_batch.py")
build = importlib.util.module_from_spec(spec)
sys.modules["annotation_eval.build_timing_batch"] = build
spec.loader.exec_module(build)


def names(prefix, count, suffix):
    return [f"{prefix}{i:04d}{suffix}" for i in range(count)]


def fake_datasets():
    return {"kvasir-seg": names("k", 300, ".jpg"), "busi": names("benign (", 200, ").png")}


def test_sizes_and_test_half_only():
    batch = build.sample_batch(fake_datasets(), build.SIZES, seed=1)
    assert sum(1 for i in batch if i["dataset"] == "kvasir-seg") == 40
    assert sum(1 for i in batch if i["dataset"] == "busi") == 20
    assert all(zlib.crc32(i["image"].encode("utf-8")) % 2 == 1 for i in batch)
    assert len({(i["dataset"], i["image"]) for i in batch}) == 60


def test_same_seed_same_batch_and_neutral_upload_names():
    a = build.sample_batch(fake_datasets(), build.SIZES, seed=3)
    b = build.sample_batch(fake_datasets(), build.SIZES, seed=3)
    assert a == b
    busi = sorted(i["upload_name"] for i in a if i["dataset"] == "busi")
    assert busi == [f"{n:02d}.png" for n in range(1, 21)]
    assert not any("benign" in i["upload_name"] for i in a)


def test_only_given_candidates_are_drawn():
    # images without a lesion are left out by the caller; nothing outside the list may appear
    data = fake_datasets()
    batch = build.sample_batch(data, build.SIZES, seed=5)
    assert all(i["image"] in data[i["dataset"]] for i in batch)


def test_too_few_candidates_raise():
    with pytest.raises(ValueError):
        build.sample_batch({"kvasir-seg": names("k", 30, ".jpg"), "busi": names("b", 200, ".png")}, build.SIZES, 0)
