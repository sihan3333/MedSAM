def test_home_page_explains_the_workflow(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "上传 PNG 或 JPEG" in page.text
    assert "笔刷添加" in page.text
    assert "保存修改" in page.text
    assert page.headers["cache-control"] == "no-cache"


def test_create_and_get_project(client):
    created = client.post("/api/projects", json={"name": "肝脏", "description": "CT", "label_name": "病灶"})
    assert created.status_code == 201
    body = created.json()
    assert body["label_name"] == "病灶"
    assert client.get(f"/api/projects/{body['id']}").json()["name"] == "肝脏"
    assert client.post("/api/projects", json={"name": "", "description": "CT", "label_name": "病灶"}).status_code == 422
