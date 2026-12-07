import json
import subprocess
import sys

import pytest

from nano_verl.evidence import validate_evidence


@pytest.fixture
def record():
    return {
        "schema_version": 1,
        "evidence_kind": "cpu-integration",
        "criteria": ["AC08", "F05"],
        "status": "passed",
        "result": "The preflight named the missing rank file.",
        "execution": {
            "commit": "1" * 40,
            "uv_lock_sha256": "a" * 64,
            "environment": {
                "os": "Linux",
                "python": "3.11",
                "dependencies": "stdlib",
                "hardware": "x86 CPU",
                "model": "no model required",
                "data": "synthetic rank files",
            },
            "command": "python -m pytest tests/test_checkpoint_store.py",
            "exit_code": 0,
            "started_at": "2026-12-06T22:00:00+08:00",
            "finished_at": "2026-12-06T14:00:01Z",
            "seed": 17,
            "run_id": "run-1",
            "attempt_id": "A0",
            "limitations": "Local filesystem and controlled deletion.",
            "fault_timing": {
                "clock": "monotonic_ns",
                "observer": "test-parent/pid-123",
                "t_fault": 10,
                "t_detect": 20,
                "t_terminate": None,
                "t_clean": None,
                "unobserved_reason": "Preflight only, no worker was started.",
            },
        },
    }


@pytest.mark.parametrize("kind", ["protocol", "cpu-integration", "gpu", "performance", "usability"])
def test_recognizes_each_evidence_kind(record, kind):
    record["evidence_kind"] = kind
    validate_evidence(record)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("schema_version", 2),
        ("evidence_kind", "synthetic-gpu"),
        ("criteria", []),
        ("criteria", ["AC23"]),
        ("criteria", ["F09"]),
        ("status", "skipped"),
    ],
)
def test_rejects_unknown_schema_level_and_criteria(record, key, value):
    record[key] = value
    with pytest.raises(ValueError, match=key):
        validate_evidence(record)


@pytest.mark.parametrize(
    "path",
    [
        "execution.commit",
        "execution.environment",
        "execution.command",
        "result",
        "execution.fault_timing",
    ],
)
def test_missing_fields_are_identified(record, path):
    container = record
    parts = path.split(".")
    for part in parts[:-1]:
        container = container[part]
    del container[parts[-1]]
    with pytest.raises(ValueError, match=parts[-1]):
        validate_evidence(record)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("clock", "wall_clock"),
        ("observer", " "),
        ("t_detect", 9),
        ("t_fault", -1),
        ("t_clean", {"observer": "other-worker", "monotonic_ns": 40}),
        ("unobserved_reason", ""),
    ],
)
def test_rejects_incomparable_or_unexplained_fault_times(record, key, value):
    record["execution"]["fault_timing"][key] = value
    with pytest.raises(ValueError, match=key):
        validate_evidence(record)


def test_null_readings_require_a_reason(record):
    del record["execution"]["fault_timing"]["unobserved_reason"]
    with pytest.raises(ValueError, match="unobserved_reason"):
        validate_evidence(record)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("commit", "main"),
        ("exit_code", 1),
        ("finished_at", "2026-12-06T13:59:59Z"),
        ("finished_at", "2026-12-06T22:00:00"),
        ("command", "  "),
    ],
)
def test_rejects_invalid_execution(record, key, value):
    record["execution"][key] = value
    with pytest.raises(ValueError, match=key):
        validate_evidence(record)


@pytest.mark.parametrize("status", ["pending", "blocked"])
def test_unexecuted_cases_cannot_claim_measurements(record, status):
    record["status"] = status
    record["result"] = "Awaiting a provisioned test environment."
    with pytest.raises(ValueError, match="execution"):
        validate_evidence(record)
    del record["execution"]
    validate_evidence(record)


def test_failed_measurement_is_valid_evidence(record):
    record["status"] = "failed"
    record["execution"]["exit_code"] = 1
    record["result"] = "The corrupted state was accepted unexpectedly."
    validate_evidence(record)


def test_cli_distinguishes_unexecuted_failed_and_invalid_records(record, tmp_path):
    record["status"] = "failed"
    failed = tmp_path / "failed.json"
    failed.write_text(json.dumps(record), encoding="utf-8")
    del record["execution"]
    record["status"] = "pending"
    pending = tmp_path / "pending.json"
    pending.write_text(json.dumps(record), encoding="utf-8")
    args = [sys.executable, "-m", "nano_verl.evidence", str(pending), str(failed)]
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"{pending}: cpu-integration pending",
        f"{failed}: cpu-integration failed",
    ]
    pending.write_text('{"unfinished":', encoding="utf-8")
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode != 0
    assert "pending.json" in result.stderr
    assert result.stdout.splitlines() == [f"{failed}: cpu-integration failed"]
