"""Acceptance tooling contracts; constructed cohorts here are tests, not study evidence."""

import copy
import json

import pytest

from nano_verl.config import TrainConfig
from nano_verl.events import EventRecorder
from nano_verl.evidence import validate_evidence
from nano_verl.record_store import RecordStore
from nano_verl.supervisor import ProcessIdentity
from scripts.acceptance.performance import benchmark, fixture_rows, generate, inspect_fixture
from scripts.acceptance.support import console, percentile
from scripts.acceptance.usability import QUESTIONS, summarize, template


def test_disabled_detail_does_not_remove_mandatory_records(tmp_path):
    records = RecordStore.create(tmp_path / "run", run_id="run")
    records.begin_attempt("A0")
    original = [p.read_bytes() for p in records.journal_paths()]
    recorder = EventRecorder(records.path, "A0", enabled=False)
    with recorder.stage("update", step_num=1):
        recorder.emit("fail", stage="example", step_num=1)
    assert original == [p.read_bytes() for p in records.journal_paths()]
    assert recorder.sequence == recorder.dropped == 0
    records.prepare_step(
        "A0", 1, samples=[{"group_id": "G", "sample_id": "S"}], metrics={"loss": 1.0}
    )
    records.commit_step("A0", 1)
    assert records.query()["records"][0]["sample_id"] == "S"
    assert (
        TrainConfig.from_dict({"detailed_tracing": False}).compatibility_hash()
        == TrainConfig.from_dict({}).compatibility_hash()
    )
    for value in [0, 1, "false", None]:
        with pytest.raises(ValueError, match="detailed_tracing"):
            TrainConfig.from_dict({"detailed_tracing": value})


def test_diagnostic_limit_reports_actual_drops(tmp_path):
    records = RecordStore.create(tmp_path / "run", run_id="run")
    records.begin_attempt("A0")
    recorder = EventRecorder(records.path, "A0", limit=1)
    with recorder.stage("rollout", step_num=1):
        pass
    assert recorder.dropped == 1
    observed = [r for r in records.query("events")["records"] if r.get("event") == "stage_enter"]
    assert len(observed) == 1 and observed[0]["details"]["local_seq"] == 1


def test_synthetic_scale_fixture_is_valid_and_explicit(tmp_path):
    root = tmp_path / "scale"
    recipe = generate(root, runs=2, steps=3, tokens=16)
    assert inspect_fixture(root)["runs"] == 2
    assert recipe["kind"] == "synthetic-performance-fixture"
    records = RecordStore(root / "perf-000")
    assert records.summary()["completed_step"] == 3
    page = records.query(step_num=3, limit=2)
    second = records.query(step_num=3, limit=2, cursor=page["next_cursor"])
    assert len(second["records"]) == 2 and second["snapshot_id"] == page["snapshot_id"]
    assert {r["sample_id"] for r in page["records"] + second["records"]} == {"S0", "S1", "S2", "S3"}
    assert len(records.query("events", request_id="fixture-3")["records"]) == 2
    with pytest.raises(FileExistsError):
        generate(root, runs=2, steps=3, tokens=16)
    assert sum(fixture_rows(1, 16)[0]["response_mask"]) == 8


def test_percentile_uses_nearest_rank_and_retains_extreme_latency():
    assert percentile([float(i) for i in range(1, 101)]) == 95
    assert percentile([0.001] * 9 + [5]) == 5
    with pytest.raises(ValueError):
        percentile([float("nan")])


@pytest.mark.parametrize("criterion", ["NFR-P01", "NFR-U01", "NFR-U02", "NFR-R05"])
def test_evidence_accepts_existing_nfr_identifiers(criterion):
    validate_evidence(
        {
            "schema_version": 1,
            "evidence_kind": "performance",
            "status": "pending",
            "criteria": [criterion],
            "result": "Not yet measured",
        }
    )


def test_evidence_rejects_invented_nfr_identifiers():
    with pytest.raises(ValueError, match="criteria"):
        validate_evidence(
            {
                "schema_version": 1,
                "evidence_kind": "performance",
                "status": "pending",
                "criteria": ["NFR-P99"],
                "result": "Not measured",
            }
        )


def cohort():
    data = template("a" * 40)
    data["participants"] = [
        {
            "participant_id": f"P{i + 1:02d}",
            "non_developer": True,
            "first_step_seconds": 600,
            "start_assisted": False,
            "explanation_assisted": False,
            "explanation_seconds": 900,
            **dict.fromkeys(QUESTIONS, True),
            "sample_case": {
                "run_id": "unit-fixture",
                "attempt_id": "A0",
                "step_num": 1,
                "group_id": "G",
                "sample_id": "S",
                "snapshot_id": "unit-snapshot",
            },
        }
        for i in range(10)
    ]
    return data


def test_empty_template_and_partial_cohort_stay_pending():
    assert summarize(template("a" * 40))["status"] == "pending"
    data = cohort()
    data["participants"].pop()
    assert summarize(data)["status"] == "pending"
    data["source_kind"] = "pilot"
    assert summarize(data)["status"] == "pending"


def test_study_retains_failures_and_checks_thresholds():
    data = cohort()
    assert summarize(data)["status"] == "passed"
    person = data["participants"][0]
    person["first_step_seconds"] = None
    person["failure_note"] = "Did not enter first Step"
    report = summarize(data)
    assert (
        report["status"] == "passed"
        and report["first_step_success_rate"] == 0.9
        and len(report["outcomes"]) == 10
    )
    data["participants"][1]["first_step_seconds"] = 601
    data["participants"][1]["failure_note"] = "Above ten-minute threshold"
    assert summarize(data)["status"] == "failed"
    data = cohort()
    data["participants"][0]["ranks_correct"] = False
    data["participants"][0]["failure_note"] = "Confused rollout and update Rank"
    assert summarize(data)["status"] == "failed"


@pytest.mark.parametrize(
    "change", ["duplicate", "developer", "nan", "flag", "fixture", "missing_reason"]
)
def test_invalid_or_explicit_fixture_cohort_cannot_pass(change):
    data = copy.deepcopy(cohort())
    if change == "duplicate":
        data["participants"][1]["participant_id"] = "P01"
    elif change == "developer":
        data["participants"][0]["non_developer"] = False
    elif change == "nan":
        data["participants"][0]["first_step_seconds"] = float("nan")
    elif change == "flag":
        data["participants"][0]["reward_correct"] = "true"
    elif change == "fixture":
        data["source_kind"] = "test-fixture"
    else:
        data["participants"][0]["first_step_seconds"] = None
    with pytest.raises(ValueError):
        summarize(data)


@pytest.mark.integration
def test_real_http_benchmark_uses_own_server_and_snapshot_pages(tmp_path):
    root = tmp_path / "scale"
    recipe = generate(root, runs=3, steps=6, tokens=16)
    with console(root, tmp_path / "output") as (url, pid):
        identity = ProcessIdentity.capture(pid)
        report = benchmark(url, recipe, count=8, concurrency=2, warmup=4)
        assert not report["failed_operations"]
        assert report["http_responses"] == 10
        assert report["all"]["count"] == 8
        assert set(report["per_operation"]) == {
            "sample-pages",
            "metrics-page",
            "events",
            "run-list",
        }
    assert identity.status() == "exited"
    assert json.loads((root / "benchmark.json").read_text())["runs"] == 3


def test_memory_sampler_reads_verified_local_process_and_stops(tmp_path):
    import os
    import time

    from nano_verl.lifecycle_io import write_json
    from scripts.acceptance.tracing import MemorySampler

    registry = tmp_path / "attempts" / "A0" / "supervisor.json"
    write_json(
        registry, {"controller": vars(ProcessIdentity.capture(os.getpid())), "processes": {}}
    )
    with MemorySampler(tmp_path, "A0") as sampler:
        end = time.monotonic() + 2
        while sampler.samples < 2 and time.monotonic() < end:
            time.sleep(0.02)
    assert sampler.samples >= 2 and sampler.peak > 0
    assert sampler.errors == [] and not sampler.thread.is_alive()
