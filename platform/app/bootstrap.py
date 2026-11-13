import importlib.util
import sys
from pathlib import Path


def load_worker():
    if "annotation_worker.jobs" in sys.modules:
        return sys.modules["annotation_worker.jobs"]
    path = Path(__file__).resolve().parents[1] / "worker" / "jobs.py"
    spec = importlib.util.spec_from_file_location("annotation_worker.jobs", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["annotation_worker.jobs"] = module
    spec.loader.exec_module(module)
    return module
