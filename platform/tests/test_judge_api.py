import io
from datetime import datetime, timedelta, timezone
from uuid import UUID

from PIL import Image

from annotation_app.models import Annotation
from helpers import FakeInferClient

jobs = __import__("annotation_app.bootstrap", fromlist=["load_worker"]).load_worker()


def make_project(client, threshold=None):
    body = {"name": "息肉", "description": "内镜", "label_name": "息肉"}
    if threshold is not None:
        body["judge_threshold"] = threshold
    return client.post("/api/projects", json=body).json()


def upload(client, project_id, count):
    files = []
    for i in range(count):
        buffer = io.BytesIO()
        Image.new("L", (6, 6), color=10).save(buffer, format="PNG")
        files.append(("files", (f"img{i}.png", buffer.getvalue(), "image/png")))
    return client.post(f"/api/projects/{project_id}/images", files=files).json()


def predict(client, session, task_id, stability):
    job = client.post(f"/api/tasks/{task_id}/infer", json={"box": [0, 0, 2, 2]}).json()
    jobs.process_job(session, UUID(job["job_id"]), FakeInferClient(stability=stability))


def test_project_threshold_round_trips_and_is_validated(client):
    project = make_project(client, threshold=0.898)
    assert project["judge_threshold"] == 0.898
    assert client.get(f"/api/projects/{project['id']}").json()["judge_threshold"] == 0.898
    assert make_project(client)["judge_threshold"] is None
    bad = client.post("/api/projects", json={"name": "a", "description": "b", "label_name": "c", "judge_threshold": 1.5})
    assert bad.status_code == 422


def test_task_list_carries_score_and_flag_and_sorts_by_risk(client, session):
    project = make_project(client, threshold=0.898)
    a, b, c, d = upload(client, project["id"], 4)
    predict(client, session, a["id"], 0.95)
    predict(client, session, b["id"], 0.60)
    predict(client, session, c["id"], 0.80)
    # d has no prediction
    listed = {t["id"]: t for t in client.get(f"/api/projects/{project['id']}/tasks").json()}
    assert listed[a["id"]]["judge_score"] == 0.95 and listed[a["id"]]["judge_flag"] is False
    assert listed[b["id"]]["judge_flag"] is True
    assert listed[d["id"]]["judge_score"] is None and listed[d["id"]]["judge_flag"] is None
    ordered = [t["id"] for t in client.get(f"/api/projects/{project['id']}/tasks?sort=judge").json()]
    assert ordered == [b["id"], c["id"], a["id"], d["id"]]
    assert client.get(f"/api/projects/{project['id']}/tasks?sort=name").status_code == 422


def test_latest_prediction_decides_the_score(client, session):
    project = make_project(client, threshold=0.898)
    [task] = upload(client, project["id"], 1)
    predict(client, session, task["id"], 0.50)
    predict(client, session, task["id"], 0.93)
    [listed] = client.get(f"/api/projects/{project['id']}/tasks").json()
    assert listed["judge_score"] == 0.93


def test_flag_is_empty_without_a_project_threshold(client, session):
    project = make_project(client)
    [task] = upload(client, project["id"], 1)
    predict(client, session, task["id"], 0.50)
    [listed] = client.get(f"/api/projects/{project['id']}/tasks").json()
    assert listed["judge_score"] == 0.50 and listed["judge_flag"] is None


def test_single_task_view_hides_the_score(client, session):
    project = make_project(client, threshold=0.898)
    [task] = upload(client, project["id"], 1)
    predict(client, session, task["id"], 0.50)
    body = client.get(f"/api/tasks/{task['id']}").json()
    assert "judge_score" not in body and "judge_flag" not in body
    assert "0.5" not in str(body.get("latest_prediction"))


def test_annotation_records_opened_at(client, session):
    project = make_project(client)
    first, second, third = upload(client, project["id"], 3)
    for task in (first, second, third):
        predict(client, session, task["id"], 0.9)
    opened = datetime.now(timezone.utc) - timedelta(seconds=30)
    saved = client.post(f"/api/tasks/{first['id']}/annotations",
                        json={"action": "accept", "opened_at": opened.isoformat()})
    assert saved.status_code == 201
    stored = session.get(Annotation, UUID(saved.json()["id"]))
    assert abs((stored.opened_at - opened).total_seconds()) < 1e-3
    assert stored.created_at > stored.opened_at

    without = client.post(f"/api/tasks/{second['id']}/annotations", json={"action": "accept"})
    assert session.get(Annotation, UUID(without.json()["id"])).opened_at is None

    future = datetime.now(timezone.utc) + timedelta(minutes=5)
    rejected = client.post(f"/api/tasks/{third['id']}/annotations",
                           json={"action": "accept", "opened_at": future.isoformat()})
    assert rejected.status_code == 422
