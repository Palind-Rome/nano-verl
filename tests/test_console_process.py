"""Exercise the Web adapter with actual files and supervised CPU training."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from nano_verl.checkpoint_store import CheckpointStore
from nano_verl.lifecycle_io import write_json
from nano_verl.record_store import RecordStore
from nano_verl.supervisor import ProcessIdentity
from nano_verl.web import create_app


@pytest.fixture
def web_console(tmp_path):
    app = create_app(tmp_path / "runs")
    service = app.state.service
    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.headers["x-nano-verl-token"] = client.get("/api/csrf").json()["token"]
        try:
            yield client, service
        finally:
            for run in service.list_runs():
                if run.get("attempt_id"):
                    supervisor = service._supervisor(service.path(run["run_id"]), run["attempt_id"])
                    if supervisor and supervisor.read()["state"] == "monitoring":
                        supervisor.finish("failed", "isolated test teardown")
                        supervisor.wait(40)


def configuration(**updates):
    return {
        "model": {"kind": "tiny", "hidden_size": 8},
        "device": "cpu",
        "world_size": 2,
        "prompts_per_step": 2,
        "group_size": 3,
        "max_new_tokens": 3,
        "steps": 7,
        "checkpoint_every": 5,
        **updates,
    }


def post(client, path, **body):
    return client.post(f"/api/{path}", json=body)


def test_web_reports_input_fields_before_start(web_console, tmp_path):
    client, service = web_console
    dataset = tmp_path / "prompts.jsonl"
    dataset.write_text('{"prompt":"1+1","answer":"2"}\n\n{"prompt":"","answer":"3"}\n')
    cases = [
        (configuration(model={"kind": "hf", "path": str(tmp_path / "missing")}), "model.path"),
        (configuration(data_path=str(dataset)), "data_path"),
        (configuration(prompts_per_step=3), "prompts_per_step * group_size"),
    ]
    for config, field in cases:
        for path in ("validate", "runs"):
            response = post(client, path, config=config)
            assert response.status_code == 422, response.text
            assert field in response.json()["detail"]
            if field == "data_path":
                assert "line 3" in response.json()["detail"]
                assert "prompt" in response.json()["detail"]
    assert post(client, "validate", config=configuration()).status_code == 200
    assert not service.list_runs()


@pytest.mark.integration
def test_real_web_recovery_rechecks_manifest_and_only_admits_one_attempt(web_console):
    client, service = web_console
    original = service.start(
        configuration(), run_id="recover", fault_plan={"kind": "stale_ack", "step": 7, "rank": 0}
    )
    status = service.wait("recover", 240)
    assert status["state"] == "failed" and status["cleanup_status"] == "succeeded", status
    assert status["completed_step"] == 6
    assert (status["failure_stage"], status["failure_rank"]) == ("update", 0)
    run = service.path("recover")
    records = RecordStore(run)
    store = CheckpointStore(run)
    checkpoint = next(c for c in store.catalog() if c["step_num"] == 5)
    params = {"checkpoint_id": checkpoint["checkpoint_id"], "steps": 8}
    path = "runs/recover"
    assert post(client, f"{path}/resume", **params, confirmed=True).status_code == 422
    plan = post(client, f"{path}/preflight", **params).json()
    assert plan["valid"] and (plan["completed_step"], plan["recoverable_step"]) == (6, 5)
    assert plan["replay_from"] == 6
    assert plan["cleanup_status"] == "succeeded"

    manifest_path = store.root / checkpoint["checkpoint_id"] / "manifest.json"
    optimizer = manifest_path.parent / "rank_0000" / "optimizer.pt"
    held = optimizer.with_suffix(".held")
    optimizer.rename(held)
    try:
        damaged = post(client, f"{path}/preflight", **params).json()
        assert not damaged["valid"]
        assert any(
            error["field"] == "checkpoint" and "optimizer.pt" in error["message"]
            for error in damaged["errors"]
        )
    finally:
        held.rename(optimizer)

    manifest = json.loads(manifest_path.read_text())
    # Keep complete, real checkpoint files. Changing metadata invalidates the confirmation.
    altered = {**manifest, "metadata": {**manifest["metadata"], "code_hash": "0" * 64}}
    write_json(manifest_path, altered)
    try:
        incompatible = post(client, f"{path}/preflight", **params).json()
        assert not incompatible["valid"]
        assert "code_hash" in [error["field"] for error in incompatible["errors"]]
        stale = post(
            client,
            f"{path}/resume",
            **params,
            confirmed=True,
            confirmation_token=plan["confirmation_token"],
        )
        assert stale.status_code == 422 and "code_hash" in stale.json()["detail"]
    finally:
        write_json(manifest_path, manifest)

    saved = run / "config.json"
    config = json.loads(saved.read_text())
    write_json(saved, {**config, "world_size": 1})
    try:
        wrong_world = post(client, f"{path}/preflight", **params).json()
        assert not wrong_world["valid"]
        assert "world_size" in [error["field"] for error in wrong_world["errors"]]
    finally:
        write_json(saved, config)
    assert len(records.query("attempts", attempt="all")["records"]) == 1

    args = {**params, "confirmed": True, "confirmation_token": plan["confirmation_token"]}
    accepted = post(client, f"{path}/resume", **args)
    assert accepted.status_code == 200, accepted.text
    resumed = accepted.json()
    assert resumed["attempt_id"] != original["attempt_id"]
    assert post(client, f"{path}/resume", **args).status_code == 409
    done = service.wait("recover", 240)
    assert (done["state"], done["completed_step"], done["cleanup_status"]) == (
        "completed",
        8,
        "succeeded",
    )
    replay = post(client, f"{path}/resume", **args)
    assert replay.status_code == 422 and "preflight changed" in replay.json()["detail"]
    assert len(records.query("attempts", attempt="all")["records"]) == 2
    assert {s["attempt_id"] for s in records.query(step_num=6)["records"]} == {
        resumed["attempt_id"]
    }
    assert records.query(attempt=original["attempt_id"], step_num=6)["records"]


@pytest.mark.integration
def test_real_web_stop_reports_saved_terminal_state(web_console):
    client, service = web_console
    created = post(client, "runs", config=configuration(steps=1000, checkpoint_every=5))
    assert created.status_code == 201, created.text
    run, attempt = created.json()["run_id"], created.json()["attempt_id"]
    assert created.json()["state"] == "queued"
    path = f"runs/{run}"
    before = time.monotonic()
    reply = post(client, f"{path}/stop", attempt_id=attempt)
    assert time.monotonic() - before < 2
    assert reply.status_code == 200 and reply.json()["state"] == "stopping"
    blocked = client.get("/api/command-state").json()["blocker"]
    assert run in blocked
    assert post(client, "runs", config=configuration()).status_code == 409
    stopped = service.wait(run, 240)
    assert stopped["state"] == "stopped" and stopped["cleanup_status"] == "succeeded", stopped
    assert CheckpointStore(service.path(run)).latest()["step_num"] == stopped["completed_step"]
    assert post(client, f"{path}/stop", attempt_id=attempt).json()["state"] == "stopped"
    supervisor = service._supervisor(service.path(run), attempt)
    state = supervisor.read()
    assert all(
        ProcessIdentity(**p["identity"]).status() == "exited" for p in state["processes"].values()
    )
    assert client.get("/api/command-state").json()["blocker"] is None
