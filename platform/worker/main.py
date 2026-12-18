import importlib.util
import os
import sys
from pathlib import Path

from redis import Redis
from rq import Queue, SimpleWorker, Worker

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
app_spec = importlib.util.spec_from_file_location("annotation_app", APP / "__init__.py", submodule_search_locations=[str(APP)])
app_module = importlib.util.module_from_spec(app_spec)
sys.modules["annotation_app"] = app_module
app_spec.loader.exec_module(app_module)
worker_spec = importlib.util.spec_from_file_location(
    "annotation_worker.jobs",
    Path(__file__).with_name("jobs.py"),
)
worker_module = importlib.util.module_from_spec(worker_spec)
sys.modules["annotation_worker.jobs"] = worker_module
worker_spec.loader.exec_module(worker_module)

from annotation_app.settings import Settings


def worker_class() -> type[Worker]:
    # RQ's default Worker runs each job in a forked child. Windows has no fork,
    # so the local CPU setup runs jobs in the worker process instead.
    return Worker if hasattr(os, "fork") else SimpleWorker


def main() -> None:
    settings = Settings()
    connection = Redis.from_url(settings.redis_url)
    queue = Queue("medsam", connection=connection)
    worker_class()([queue], connection=connection).work()


if __name__ == "__main__":
    main()
