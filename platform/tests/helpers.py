import io
from uuid import UUID

from PIL import Image

from annotation_app.bootstrap import load_worker
from annotation_app.settings import Settings


class FakeInferClient:
    def __init__(self, stability: float | None = None) -> None:
        self.stability = stability

    def infer(self, image_relative_path, box, output_relative_path):
        root = Settings().data_root
        image = Image.open(root / image_relative_path)
        destination = root / output_relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", image.size, color=255).save(destination)
        return load_worker().InferResponse(image.size[0], image.size[1], 5, self.stability)


class ExplodingInferClient:
    def __init__(self, message: str) -> None:
        self.message = message

    def infer(self, image_relative_path, box, output_relative_path):
        raise RuntimeError(self.message)


def upload_image(client, width: int, height: int) -> dict:
    project = client.post("/api/projects", json={"name": "肝脏", "description": "CT", "label_name": "病灶"})
    image = Image.new("L", (width, height), color=10)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    response = client.post(
        f"/api/projects/{project.json()['id']}/images",
        files=[("files", ("scan.png", buffer.getvalue(), "image/png"))],
    )
    return response.json()[0]
