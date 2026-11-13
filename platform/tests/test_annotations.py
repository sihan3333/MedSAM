import base64
import io
from uuid import UUID

from PIL import Image

from annotation_app.models import Annotation
from helpers import FakeInferClient, upload_image


def png_b64(width: int, height: int) -> str:
    image = Image.new("L", (width, height), color=255)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def run_prediction(client, session, task_id: str, box: list[int]) -> None:
    load_worker = __import__("annotation_app.bootstrap", fromlist=["load_worker"]).load_worker
    response = client.post(f"/api/tasks/{task_id}/infer", json={"box": box})
    load_worker().process_job(session, UUID(response.json()["job_id"]), FakeInferClient())


def test_accept_requires_prediction_and_edits_keep_history(client, session):
    task = upload_image(client, width=4, height=4)
    assert client.post(f"/api/tasks/{task['id']}/annotations", json={"action": "accept"}).status_code == 409
    edited = client.post(
        f"/api/tasks/{task['id']}/annotations",
        json={"action": "edit", "mask_png_base64": png_b64(4, 4)},
    )
    assert edited.status_code == 201
    assert edited.json()["dice_vs_prediction"] is None
    run_prediction(client, session, task["id"], box=[0, 0, 2, 2])
    accepted = client.post(f"/api/tasks/{task['id']}/annotations", json={"action": "accept"})
    assert accepted.json()["dice_vs_prediction"] == 1.0
    assert session.query(Annotation).filter_by(task_id=task["id"]).count() == 2
    assert client.get(f"/api/tasks/{task['id']}").json()["latest_annotation"]["action"] == "accept"
