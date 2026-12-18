"""Start one platform process on the host.

Run from the repository root, after `docker compose -f platform/docker-compose.yml up -d`
and `python -m alembic -c platform/alembic.ini upgrade head`:

    python platform/run.py infer    # MedSAM inference service, 127.0.0.1:8001
    python platform/run.py worker   # Redis worker for infer jobs
    python platform/run.py app      # business service and pages, 127.0.0.1:8000

Settings come from environment variables (see platform/.env.example).
"""

import argparse
import importlib.util
import sys
from pathlib import Path

PLATFORM = Path(__file__).resolve().parent


def _load(name: str, path: Path, package: bool = False):
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)] if package else None
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("process", choices=["app", "infer", "worker"])
    parser.add_argument("--port", type=int, help="defaults: app 8000, infer 8001")
    args = parser.parse_args()

    if args.process == "worker":
        _load("annotation_worker_main", PLATFORM / "worker" / "main.py").main()
        return

    import uvicorn

    _load("annotation_app", PLATFORM / "app" / "__init__.py", package=True)
    from annotation_app.settings import Settings

    settings = Settings()
    if args.process == "app":
        from annotation_app.bootstrap import load_worker
        from annotation_app.main import create_app

        load_worker()
        uvicorn.run(create_app(settings), host="127.0.0.1", port=args.port or 8000)
    else:
        infer = _load("annotation_infer_main", PLATFORM / "infer" / "main.py")
        uvicorn.run(infer.create_infer_app(settings), host="127.0.0.1", port=args.port or 8001)


if __name__ == "__main__":
    main()
