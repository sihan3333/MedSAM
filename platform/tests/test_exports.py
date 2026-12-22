import json
from uuid import UUID

from helpers import FakeInferClient


def test_export_includes_only_accepted_tasks(client, session, data_root):
    project = client.post("/api/projects", json={"name": "肝脏", "description": "CT", "label_name": "病灶"}).json()
    from io import BytesIO
    from PIL import Image

    def add_image(name: str) -> dict:
        image = Image.new("L", (4, 4), color=10)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        response = client.post(
            f"/api/projects/{project['id']}/images",
            files=[("files", (name, buffer.getvalue(), "image/png"))],
        )
        return response.json()[0]

    accepted = add_image("accepted.png")
    predicted = add_image("predicted.png")
    worker = __import__("annotation_app.bootstrap", fromlist=["load_worker"]).load_worker()
    accepted_job = client.post(f"/api/tasks/{accepted['id']}/infer", json={"box": [0, 0, 2, 2]})
    predicted_job = client.post(f"/api/tasks/{predicted['id']}/infer", json={"box": [0, 0, 2, 2]})
    worker.process_job(session, UUID(accepted_job.json()["job_id"]), FakeInferClient())
    worker.process_job(session, UUID(predicted_job.json()["job_id"]), FakeInferClient())
    assert client.post(f"/api/tasks/{accepted['id']}/annotations", json={"action": "accept"}).status_code == 201
    response = client.post(f"/api/projects/{project['id']}/exports")
    worker.process_job(session, UUID(response.json()["job_id"]), FakeInferClient())
    job = client.get(f"/api/jobs/{response.json()['job_id']}").json()
    assert job["status"] == "succeeded"
    assert job["result"]["task_count"] == 1
    lines = (data_root / job["result"]["relative_path"] / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    assert record["task_id"] == accepted["id"]
    assert record["filename"] == accepted["filename"]
    assert set(record) >= {"task_id", "filename", "image", "mask", "box", "action", "dice", "model_version"}
    export_dir = data_root / job["result"]["relative_path"]
    assert (export_dir / record["image"]).is_file()
    assert (export_dir / record["mask"]).is_file()
