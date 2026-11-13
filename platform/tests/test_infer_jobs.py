from uuid import UUID

from rq import Queue

from annotation_app.models import Prediction
from helpers import ExplodingInferClient, FakeInferClient, upload_image

jobs = __import__("annotation_app.bootstrap", fromlist=["load_worker"]).load_worker()


def test_box_edges_and_job_success(client, session):
    task = upload_image(client, width=10, height=8)
    edge = client.post(f"/api/tasks/{task['id']}/infer", json={"box": [0, 0, 10, 8]})
    assert edge.status_code == 202
    assert client.post(f"/api/tasks/{task['id']}/infer", json={"box": [0, 0, 0, 8]}).status_code == 422
    assert client.post(f"/api/tasks/{task['id']}/infer", json={"box": [0, 0, 11, 8]}).status_code == 422
    assert client.post(f"/api/tasks/{task['id']}/infer", json={"box": [0.5, 0, 2, 2]}).status_code == 422
    jobs.process_job(session, UUID(edge.json()["job_id"]), FakeInferClient())
    job = client.get(f"/api/jobs/{edge.json()['job_id']}").json()
    assert job["status"] == "succeeded"
    assert job["result"]["latency_ms"] >= 0
    assert client.get(f"/api/tasks/{task['id']}").json()["status"] == "predicted"


def test_second_success_appends_prediction(client, session):
    task = upload_image(client, width=6, height=6)
    first = client.post(f"/api/tasks/{task['id']}/infer", json={"box": [0, 0, 2, 2]})
    second = client.post(f"/api/tasks/{task['id']}/infer", json={"box": [1, 1, 3, 3]})
    jobs.process_job(session, UUID(first.json()["job_id"]), FakeInferClient())
    jobs.process_job(session, UUID(second.json()["job_id"]), FakeInferClient())
    assert session.query(Prediction).filter_by(task_id=task["id"]).count() == 2


def test_enqueue_uses_medsam_queue():
    connection = __import__("fakeredis").FakeRedis()
    job_id = UUID("00000000-0000-0000-0000-000000000001")
    jobs.enqueue_job(connection, job_id)
    assert Queue("medsam", connection=connection).job_ids == [str(job_id)]


def test_failure_restores_previous_prediction_without_traceback(client, session):
    task = upload_image(client, width=6, height=6)
    first = client.post(f"/api/tasks/{task['id']}/infer", json={"box": [0, 0, 2, 2]})
    jobs.process_job(session, UUID(first.json()["job_id"]), FakeInferClient())
    second = client.post(f"/api/tasks/{task['id']}/infer", json={"box": [1, 1, 3, 3]})
    jobs.process_job(session, UUID(second.json()["job_id"]), ExplodingInferClient("boom"))
    failed = client.get(f"/api/jobs/{second.json()['job_id']}").json()
    assert failed["status"] == "failed"
    assert "Traceback" not in failed["error"] and "boom" in failed["error"]
    body = client.get(f"/api/tasks/{task['id']}").json()
    assert body["status"] == "predicted"
    assert session.query(Prediction).filter_by(task_id=task["id"]).count() == 1
