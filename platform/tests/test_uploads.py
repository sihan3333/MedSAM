import io

from PIL import Image


def grayscale_png_bytes(width: int, height: int) -> bytes:
    image = Image.new("L", (width, height), color=128)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def jpeg_bytes(width: int, height: int) -> bytes:
    image = Image.new("RGB", (width, height), color=(10, 20, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def create_project(client) -> str:
    response = client.post("/api/projects", json={"name": "肝脏", "description": "CT", "label_name": "病灶"})
    assert response.status_code == 201
    return response.json()["id"]


def test_upload_png_and_jpeg_and_reject_text(client, tmp_data):
    project_id = create_project(client)
    response = client.post(
        f"/api/projects/{project_id}/images",
        files=[
            ("files", ("gray.png", grayscale_png_bytes(3, 2), "image/png")),
            ("files", ("scan.jpg", jpeg_bytes(5, 4), "image/jpeg")),
        ],
    )
    assert response.status_code == 201
    tasks = client.get(f"/api/projects/{project_id}/tasks").json()
    assert [task["status"] for task in tasks] == ["pending", "pending"]
    assert tasks[0]["width"] == 3 and tasks[0]["height"] == 2
    rejected = client.post(
        f"/api/projects/{project_id}/images",
        files=[("files", ("a.txt", b"hello", "text/plain"))],
    )
    assert rejected.status_code == 415
    assert len(client.get(f"/api/projects/{project_id}/tasks").json()) == 2
