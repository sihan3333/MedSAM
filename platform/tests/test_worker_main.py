import importlib.util
import os
from pathlib import Path

from rq import SimpleWorker, Worker

MAIN = Path(__file__).resolve().parents[1] / "worker" / "main.py"
spec = importlib.util.spec_from_file_location("annotation_worker_main", MAIN)
worker_main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker_main)


def test_worker_class_matches_platform():
    expected = Worker if hasattr(os, "fork") else SimpleWorker
    assert worker_main.worker_class() is expected


def test_worker_class_without_fork(monkeypatch):
    monkeypatch.delattr(os, "fork", raising=False)
    assert worker_main.worker_class() is SimpleWorker
