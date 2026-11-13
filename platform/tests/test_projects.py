def test_create_and_get_project(client):
    created = client.post("/api/projects", json={"name": "肝脏", "description": "CT", "label_name": "病灶"})
    assert created.status_code == 201
    body = created.json()
    assert body["label_name"] == "病灶"
    assert client.get(f"/api/projects/{body['id']}").json()["name"] == "肝脏"
    assert client.post("/api/projects", json={"name": "", "description": "CT", "label_name": "病灶"}).status_code == 422
