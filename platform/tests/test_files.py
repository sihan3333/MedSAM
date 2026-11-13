def test_file_route_rejects_escape(client, tmp_data, tmp_path):
    outside = tmp_path.parent / "outside-secret"
    outside.mkdir(exist_ok=True)
    outside.joinpath("secret.txt").write_text("no")
    kept = tmp_data / "projects" / "scan.png"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"png")
    assert client.get("/api/files/projects/scan.png").content == b"png"
    assert client.get("/api/files/../secret.txt").status_code == 404
    assert client.get("/api/files/C:/Windows/win.ini").status_code == 404
    assert client.get("/api/files/projects\\secret.txt").status_code == 404
