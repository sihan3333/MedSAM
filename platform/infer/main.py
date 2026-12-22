import importlib.util
import sys
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

APP = Path(__file__).resolve().parents[1] / "app"
spec = importlib.util.spec_from_file_location(
    "annotation_app",
    APP / "__init__.py",
    submodule_search_locations=[str(APP)],
)
module = importlib.util.module_from_spec(spec)
sys.modules["annotation_app"] = module
spec.loader.exec_module(module)

from annotation_app.paths import resolve_data_path
from annotation_app.settings import Settings

INFER = Path(__file__).resolve().parent
infer_spec = importlib.util.spec_from_file_location("annotation_infer.segment", INFER / "segment.py")
infer_module = importlib.util.module_from_spec(infer_spec)
sys.modules["annotation_infer.segment"] = infer_module
infer_spec.loader.exec_module(infer_module)


class InferRequest(BaseModel):
    image_relative_path: str
    box: list[int]
    output_relative_path: str


def create_infer_app(settings: Settings) -> FastAPI:
    app = FastAPI()
    app.state.settings = settings

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/infer")
    def infer(body: InferRequest) -> dict[str, int | float | None]:
        root = Path(settings.data_root)
        result = infer_module.segment_image(
            resolve_data_path(root, body.image_relative_path),
            body.box,
            resolve_data_path(root, body.output_relative_path),
            Path(settings.medsam_checkpoint),
            settings.device,
        )
        return {
            "width": result.width,
            "height": result.height,
            "latency_ms": result.latency_ms,
            "stability": result.stability,
        }

    return app
