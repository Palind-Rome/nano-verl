"""Real file/HTTP boundary tests; actual training is separately marked integration."""

import io
import json
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from nano_verl.cli import main
from nano_verl.record_store import RecordStore
from nano_verl.web import create_app


@pytest.fixture
def console(tmp_path):
    app = create_app(tmp_path / "runs")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.headers["X-Nano-Verl-Token"] = client.get("/api/csrf").json()["token"]
        yield client, app.state.service
    for run in app.state.service.list_runs():
        if not run.get("attempt_id"):
            continue
        supervisor = app.state.service._supervisor(
            app.state.service.path(run["run_id"]), run["attempt_id"]
        )
        if supervisor and supervisor.read()["state"] != "finished":
            supervisor.finish("failed", "HTTP test teardown")
            supervisor.wait(40)


def seed(service):
    path = service.path("saved", must_exist=False)
    records = RecordStore.create(path, run_id="saved")
    records.begin_attempt("A0")
    records.prepare_step(
        "A0",
        1,
        samples=[{"sample_id": "S1", "group_id": "G1", "response": "<script>unsafe</script>"}],
        metrics={"loss": 0.5},
    )
    records.commit_step("A0", 1)
    records.finish_attempt("A0", "completed")
    (path / "config.json").write_text("{}")
    (path / "status.json").write_text(
        json.dumps({"attempt_id": "A0", "state": "completed", "cleanup_status": "succeeded"})
    )
    return records


def test_views_and_headers(console):
    client, _ = console
    response = client.get("/")
    assert response.status_code == 200
    for view in ["list", "create", "running", "results"]:
        assert f'id="view-{view}"' in response.text
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert "innerHTML" not in client.get("/assets/app.js").text
    assert client.get("/assets/secret").status_code == 404


def test_origin_token_host_and_input_boundaries(console):
    client, service = console
    for headers in [
        {"X-Nano-Verl-Token": ""},
        {"Origin": "https://elsewhere.example"},
        {"Sec-Fetch-Site": "cross-site"},
    ]:
        assert client.post("/api/runs", json={}, headers=headers).status_code == 403
    assert client.get("/api/csrf", headers={"Host": "attacker.example"}).status_code == 403
    for invalid in [
        {"world_size": 200},
        {"steps": True},
        {"group_size": 1},
        {"max_minutes": 0},
        {"unknown": 1},
        {"device": []},
        {"model": {"kind": []}},
        {"swanlab_mode": "cloud"},
        {"ray_address": "remote:1234"},
    ]:
        response = client.post("/api/runs", json={"config": invalid})
        assert response.status_code == 422, response.text
    assert client.post("/api/runs", content="not json").status_code == 422
    assert client.post("/api/runs", json=[]).status_code == 422
    assert client.post("/api/validate", content="x" * 65537).status_code == 413
    assert service.list_runs() == []


def test_same_snapshot_query_paging_and_export(console):
    client, service = console
    records = seed(service)
    page = client.get("/api/runs/saved/samples?step_num=1&sample_id=S1").json()
    expected = records.query(step_num=1, sample_id="S1")
    assert {k: v for k, v in page.items() if k != "samples"} == expected
    assert page["records"][0]["response"].startswith("<script>")
    assert client.get("/api/runs/saved/samples?limit=0").status_code == 422
    assert (
        client.get("/api/runs/saved/samples", params={"request_id": "rollout-1"}).status_code == 422
    )
    assert (
        client.get("/api/runs/saved/events", params={"request_id": "rollout-1"}).status_code == 200
    )
    assert client.get("/api/runs/saved/attempts").json()["records"][0]["state"] == "completed"
    response = client.get("/api/runs/saved/export", params={"snapshot_id": expected["snapshot_id"]})
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert (
            json.loads(archive.read("export.json"))["snapshot"]["snapshot_id"]
            == expected["snapshot_id"]
        )
        assert "supervisor.json" not in archive.namelist()
    assert client.post("/api/runs/saved/resume", json={"steps": 2}).status_code == 422


def test_symlink_and_traversal_are_rejected(console, tmp_path):
    client, service = console
    external = tmp_path / "external"
    external.mkdir()
    (external / "config.json").write_text('{"secret":true}')
    (service.root / "symlink").symlink_to(external, target_is_directory=True)
    assert client.get("/api/runs/symlink").status_code in {404, 422}
    assert client.get("/api/runs/%2e%2e%2fexternal").status_code in {404, 422}
    assert client.get("/api/runs").json()["runs"] == []


def test_legacy_is_read_only_and_exportable(console):
    client, service = console
    path = service.root / "old"
    path.mkdir()
    (path / "config.json").write_text("{}")
    (path / "samples.jsonl").write_text('{"step":6}\n')
    response = client.get("/api/runs/old")
    assert response.json()["status"]["legacy"]
    assert client.post("/api/runs/old/stop", json={}).status_code == 422
    assert client.get("/api/runs/old/export").status_code == 200


@pytest.mark.integration
def test_real_http_launch_stop_preflight_confirm_and_reconnect(console):
    client, service = console
    cfg = {
        "model": {"kind": "tiny", "hidden_size": 8},
        "world_size": 2,
        "steps": 2,
        "prompts_per_step": 2,
        "group_size": 2,
        "max_new_tokens": 3,
    }
    assert client.post("/api/validate", json={"config": cfg}).status_code == 200
    response = client.post("/api/runs", json={"config": cfg})
    assert response.status_code == 201, response.text
    run = response.json()["run_id"]
    attempt = response.json()["attempt_id"]
    begin = time.perf_counter()
    stopped = client.post(f"/api/runs/{run}/stop", json={"attempt_id": attempt})
    assert stopped.json()["state"] == "stopping" and time.perf_counter() - begin < 2
    assert client.post("/api/runs", json={"config": cfg}).status_code == 409
    assert service.wait(run, 240)["state"] == "stopped"
    plan = client.post(f"/api/runs/{run}/preflight", json={"steps": 2}).json()
    assert plan["valid"]
    assert service.status(run)["attempt_id"] == attempt
    bad = client.post(
        f"/api/runs/{run}/resume",
        json={"steps": 2, "confirmed": True, "confirmation_token": "stale"},
    )
    assert bad.status_code == 422
    result = client.post(
        f"/api/runs/{run}/resume",
        json={"steps": 2, "confirmed": True, "confirmation_token": plan["confirmation_token"]},
    )
    assert result.status_code == 200, result.text
    assert result.json()["attempt_id"] != attempt
    # A different app/HTTP session reads the same persisted run, no retained
    # Popen object or browser connection is required for training to finish.
    other = create_app(service.root)
    with TestClient(other, base_url="http://127.0.0.1") as reconnected:
        assert other.state.service.wait(run, 240)["state"] == "completed"
        status = reconnected.get(f"/api/runs/{run}").json()["status"]
        assert status["cleanup_status"] == "succeeded"
        page = reconnected.get(f"/api/runs/{run}/samples").json()
        assert page["records"] == service.trace(run)["records"]


@pytest.mark.integration
def test_real_trace_events_and_same_sample_cli_json(console, capsys):
    client, service = console
    cfg = {
        "model": {"kind": "tiny", "hidden_size": 8},
        "world_size": 2,
        "steps": 2,
        "prompts_per_step": 2,
        "group_size": 2,
        "max_new_tokens": 4,
        "checkpoint_every": 1,
    }
    response = client.post("/api/runs", json={"config": cfg})
    assert response.status_code == 201, response.text
    run = response.json()["run_id"]
    done = service.wait(run, 240)
    assert done["state"] == "completed" and done["cleanup_status"] == "succeeded"
    attempt = done["attempt_id"]

    events = client.get(
        f"/api/runs/{run}/events",
        params={"attempt": attempt, "step_num": 1, "limit": 1000},
    ).json()
    stages = [
        row
        for row in events["records"]
        if row.get("event") in {"stage_enter", "stage_exit", "fail"}
    ]
    assert stages
    for row in stages:
        details = row["details"]
        assert details["stage"] and details["process_id"] > 0
        assert details["local_seq"] >= 1 and details["monotonic_ns"] > 0
        assert details["rank"] is None or details["rank"] in {0, 1}
        assert "request_id" in details
    assert any(
        row["details"].get("duration_s") is not None
        for row in stages
        if row["event"] != "stage_enter"
    )

    request_id = next(
        row["details"]["request_id"]
        for row in stages
        if row["details"].get("stage") == "rollout" and row["details"].get("request_id")
    )
    filtered = client.get(
        f"/api/runs/{run}/events",
        params={
            "attempt": attempt,
            "step_num": 1,
            "request_id": request_id,
            "snapshot_id": events["snapshot_id"],
            "limit": 1000,
        },
    ).json()
    assert filtered["records"]
    assert {row["details"]["request_id"] for row in filtered["records"]} == {request_id}
    assert {
        row["details"]["rank"] for row in filtered["records"] if row["details"]["rank"] is not None
    } == {0, 1}

    samples = client.get(
        f"/api/runs/{run}/samples",
        params={"attempt": attempt, "step_num": 1, "limit": 1000},
    ).json()
    sample = samples["records"][0]
    same_sample = client.get(
        f"/api/runs/{run}/samples",
        params={
            "attempt": attempt,
            "step_num": 1,
            "group_id": sample["group_id"],
            "sample_id": sample["sample_id"],
            "snapshot_id": samples["snapshot_id"],
            "limit": 1000,
        },
    ).json()
    assert (
        main(
            [
                "trace",
                "--run-dir",
                str(service.path(run)),
                "--attempt",
                attempt,
                "--step",
                "1",
                "--group",
                sample["group_id"],
                "--sample",
                sample["sample_id"],
                "--snapshot",
                samples["snapshot_id"],
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["records"] == same_sample["records"]

    assert (
        main(
            [
                "trace",
                "--run-dir",
                str(service.path(run)),
                "--kind",
                "events",
                "--attempt",
                attempt,
                "--step",
                "1",
                "--request",
                request_id,
                "--snapshot",
                filtered["snapshot_id"],
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["records"] == filtered["records"]
