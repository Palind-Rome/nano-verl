"""Console API tests; subprocesses are replaced, never run training here."""

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nano_verl import web


@pytest.fixture
def console(tmp_path, monkeypatch):
    calls = []

    class FakeProcess:
        pid = 12345

        def __init__(self, args, **kwargs):
            calls.append((args, kwargs))
            self.returncode = None

        def poll(self):
            return self.returncode

    monkeypatch.setattr(web.subprocess, "Popen", FakeProcess)
    app = web.create_app(tmp_path / "runs")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        token = client.get("/api/csrf").json()["token"]
        client.headers["X-Nano-Verl-Token"] = token
        yield client, tmp_path / "runs", calls, app


def save_run(root: Path, run_id="run-test", state="completed") -> Path:
    path = root / run_id
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"steps": 2}), encoding="utf-8")
    (path / "status.json").write_text(
        json.dumps({"run_id": run_id, "state": state, "step": 2, "total_steps": 2}),
        encoding="utf-8",
    )
    return path


def test_four_views_are_served_with_security_headers(console):
    client, *_ = console
    response = client.get("/")
    assert response.status_code == 200
    for view in ("list", "create", "running", "results"):
        assert f'id="view-{view}"' in response.text
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert client.get("/assets/app.js").status_code == 200
    assert "innerHTML" not in client.get("/assets/app.js").text
    assert client.get("/assets/secret").status_code == 404


def test_missing_token_cross_origin_and_rebinding_are_rejected(console):
    client, *_ = console
    assert client.post("/api/runs", json={}, headers={"X-Nano-Verl-Token": ""}).status_code == 403
    assert (
        client.post(
            "/api/runs", json={}, headers={"Origin": "https://elsewhere.example"}
        ).status_code
        == 403
    )
    assert client.get("/api/csrf", headers={"Host": "attacker.example"}).status_code == 403
    assert (
        client.post("/api/runs", json={}, headers={"Sec-Fetch-Site": "cross-site"}).status_code
        == 403
    )


def test_invalid_resource_requests_never_launch(console):
    client, _, calls, _ = console
    for invalid in (
        {"world_size": 200},
        {"steps": True},
        {"group_size": 1},
        {"max_minutes": 0},
        {"mystery": 1},
        {"device": []},
        {"model": {"kind": []}},
    ):
        assert client.post("/api/runs", json={"config": invalid}).status_code == 422
    assert calls == []


def test_malformed_json_returns_a_client_error(console):
    client, _, calls, _ = console
    assert client.post("/api/runs", content="not json").status_code == 422
    assert client.post("/api/runs", json=[]).status_code == 422
    assert client.post("/api/validate", content="x" * 65537).status_code == 413
    assert calls == []


def test_creation_uses_cli_and_enforces_one_active_process(console, monkeypatch):
    client, root, calls, app = console
    monkeypatch.setattr(web, "_validate_config", lambda _: {"steps": 3})
    response = client.post("/api/runs", json={"config": {}})
    assert response.status_code == 201
    run_id = response.json()["run_id"]
    command, kwargs = calls[0]
    assert command[1:4] == ["-m", "nano_verl.cli", "train"]
    assert command[command.index("--run-id") + 1] == run_id
    assert not kwargs.get("shell", False)
    assert (root / run_id / "config.json").is_file()
    assert client.get(f"/api/runs/{run_id}").json()["status"]["state"] == "queued"
    assert client.post("/api/runs", json={"config": {}}).status_code == 409
    app.state.processes[run_id].returncode = 1
    assert client.get(f"/api/runs/{run_id}").json()["status"]["state"] == "failed"


def test_record_views_ignore_incomplete_json_lines(console):
    client, root, *_ = console
    path = save_run(root)
    records = [json.dumps({"step": step, "reward_mean": step / 10}) for step in range(3)]
    (path / "metrics.jsonl").write_text("\n".join(records) + '\n{"unfinished":', encoding="utf-8")
    (path / "samples.jsonl").write_text(
        json.dumps({"response": "<script>alert(1)</script>"}) + "\n", encoding="utf-8"
    )
    checkpoint = path / "checkpoints" / "step_000002"
    checkpoint.mkdir(parents=True)
    (checkpoint / "manifest.json").write_text('{"step": 2}', encoding="utf-8")
    assert len(client.get("/api/runs").json()["runs"]) == 1
    assert [
        item["step"] for item in client.get("/api/runs/run-test/metrics?limit=2").json()["metrics"]
    ] == [1, 2]
    assert (
        client.get("/api/runs/run-test/samples")
        .json()["samples"][0]["response"]
        .startswith("<script>")
    )
    assert (
        client.get("/api/runs/run-test/checkpoints").json()["checkpoints"][0]["manifest"]["step"]
        == 2
    )


def test_traversal_and_symlink_runs_are_not_exposed(console, tmp_path):
    client, root, *_ = console
    external = tmp_path / "external"
    external.mkdir()
    (external / "config.json").write_text('{"secret":true}', encoding="utf-8")
    (root / "run-symlink").symlink_to(external, target_is_directory=True)
    assert client.get("/api/runs/run-symlink").status_code == 404
    assert client.get("/api/runs/%2E%2E%2Fexternal").status_code == 404
    assert client.get("/api/runs/UPPERCASE").status_code == 404
    assert client.get("/api/runs").json()["runs"] == []


def test_stop_and_checkpoint_resume(console):
    client, root, calls, _ = console
    path = save_run(root, state="running")
    assert client.post("/api/runs/run-test/stop").status_code == 200
    assert (path / "stop.request").is_file()
    assert client.post("/api/runs/run-test/resume", json={"steps": 4}).status_code == 409
    (path / "status.json").write_text('{"state":"stopped","step":2}', encoding="utf-8")
    assert client.post("/api/runs/run-test/resume", json={"steps": 4}).status_code == 409
    checkpoint = path / "checkpoints" / "step_000002"
    checkpoint.mkdir(parents=True)
    (checkpoint / "manifest.json").write_text('{"step":2}', encoding="utf-8")
    assert client.post("/api/runs/run-test/resume", json={"steps": 4}).status_code == 200
    command = calls[0][0]
    assert command[3:] == ["resume", "--run-dir", str(path), "--steps", "4"]


def test_export_excludes_control_files_and_external_symlinks(console, tmp_path):
    client, root, *_ = console
    path = save_run(root)
    (path / "worker.lock").write_text("private lock", encoding="utf-8")
    (path / "stop.request").write_text("stop", encoding="utf-8")
    external = tmp_path / "private.txt"
    external.write_text("not an artifact", encoding="utf-8")
    (path / "external.txt").symlink_to(external)
    response = client.get("/api/runs/run-test/export")
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == {"config.json", "status.json"}


def test_resume_launch_failure_is_persisted(console):
    client, root, _, app = console
    path = save_run(root)
    checkpoint = path / "checkpoints" / "step_000002"
    checkpoint.mkdir(parents=True)
    (checkpoint / "manifest.json").write_text('{"step":2}')
    assert client.post("/api/runs/run-test/resume", json={"steps": 4}).status_code == 200
    app.state.processes["run-test"].returncode = 1
    assert client.get("/api/runs/run-test").json()["status"]["state"] == "failed"
    assert json.loads((path / "status.json").read_text())["state"] == "failed"


def test_pending_checkpoint_and_weights_are_not_exported(console):
    client, root, *_ = console
    path = save_run(root)
    pending = path / "checkpoints" / ".step_000003.pending"
    pending.mkdir(parents=True)
    (pending / "manifest.json").write_text('{"step":3}')
    (pending / "rank_0.pt").write_bytes(b"not an exported artifact")
    assert client.get("/api/runs/run-test/checkpoints").json()["checkpoints"] == []
    response = client.get("/api/runs/run-test/export")
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == {"config.json", "status.json"}
