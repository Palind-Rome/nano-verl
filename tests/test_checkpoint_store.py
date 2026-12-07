"""Real-file publication, discovery and preflight; no simulated training claims."""

import json
from pathlib import Path

import pytest

from nano_verl.checkpoint_store import CheckpointError, CheckpointStore
from nano_verl.record_store import RecordStore


@pytest.fixture
def store(tmp_path):
    RecordStore.create(tmp_path / "run", run_id="R1")
    return CheckpointStore(tmp_path / "run")


def metadata(cursor=4):
    return {
        **{
            name: "a" * 64
            for name in ["config_hash", "code_hash", "data_hash", "model_hash", "tokenizer_hash"]
        },
        "data_cursor": cursor,
    }


def writer(step=5, world=2):
    def write(directory):
        for rank in range(world):
            folder = directory / f"rank_{rank:04d}"
            folder.mkdir()
            for component in ["model", "optimizer", "rng"]:
                (folder / f"{component}.pt").write_bytes(
                    f"protocol fixture {rank} {component} {step}".encode()
                )
            (folder / "state.json").write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "rank": rank,
                        "step_num": step,
                        "policy_version": step,
                        "components": ["model", "optimizer", "rng"],
                    }
                )
            )

    return write


def publish(store, name="C5", attempt="A0", step=5):
    return store.publish(
        name,
        source_attempt_id=attempt,
        step_num=step,
        world_size=2,
        metadata=metadata(),
        writer=writer(step),
    )


def test_publish_and_open_require_complete_rank_components(store):
    published = publish(store)
    loaded = store.open("C5")
    assert loaded == published
    assert loaded["policy_version"] == 5
    assert loaded["source_attempt_id"] == "A0"
    assert len(loaded["files"]) == 9
    assert loaded["metadata"]["data_cursor"] == 4
    assert (Path(loaded["directory"]) / "manifest.json").exists()


@pytest.mark.parametrize(
    "fault",
    ["partial", "permission", "missing-optimizer", "wrong-step", "symlink", "unexpected-file"],
)
def test_failed_save_never_replaces_previous_checkpoint(store, tmp_path, fault):
    publish(store)

    def broken(directory):
        if fault == "partial":
            writer(step=6, world=1)(directory)
            raise RuntimeError("rank 1 exited")
        writer(step=6)(directory)
        if fault == "permission":
            raise PermissionError("save denied")
        if fault == "missing-optimizer":
            (directory / "rank_0001/optimizer.pt").unlink()
        if fault == "wrong-step":
            path = directory / "rank_0001/state.json"
            value = json.loads(path.read_text())
            value["step_num"] = 5
            path.write_text(json.dumps(value))
        if fault == "symlink":
            target = tmp_path / "outside"
            target.write_text("external")
            path = directory / "rank_0001/model.pt"
            path.unlink()
            path.symlink_to(target)
        if fault == "unexpected-file":
            (directory / "untracked.pt").write_text("extra")

    with pytest.raises((CheckpointError, RuntimeError, PermissionError)):
        store.publish(
            "C6",
            source_attempt_id="A0",
            step_num=6,
            world_size=2,
            metadata=metadata(),
            writer=broken,
        )
    assert store.latest()["checkpoint_id"] == "C5"
    assert [x["checkpoint_id"] for x in store.discover()] == ["C5"]


@pytest.mark.parametrize("fault", ["delete", "corrupt", "manifest-schema", "rank-set", "cursor"])
def test_open_revalidates_and_reports_damaged_state(store, fault):
    publish(store)
    directory = store.root / "C5"
    if fault == "delete":
        (directory / "rank_0001/optimizer.pt").unlink()
    elif fault == "corrupt":
        (directory / "rank_0001/model.pt").write_bytes(b"corrupted")
    elif fault == "cursor":
        (directory / "cursor.json").write_text("{}")
    else:
        path = directory / "manifest.json"
        value = json.loads(path.read_text())
        if fault == "manifest-schema":
            value["schema_version"] = 99
        else:
            value["files"].pop("rank_0001/rng.pt")
        path.write_text(json.dumps(value))
    with pytest.raises(CheckpointError):
        store.open("C5")
    assert store.discover() == []


def test_discovery_ignores_unpublished_directory_and_repairs_missing_pointer(store):
    publish(store)
    path = store.root / "C6"
    path.mkdir()
    writer(step=6)(path)
    (path / "manifest.pending").write_text("{}")
    (store.root / "latest.json").unlink()
    assert store.latest()["checkpoint_id"] == "C5"
    assert [x["checkpoint_id"] for x in store.discover()] == ["C5"]


def test_versions_reused_in_new_attempt_have_distinct_checkpoints(store):
    old = publish(store, "A0-s6", step=6)
    new = publish(store, "A1-s6", attempt="A1", step=6)
    assert old["directory"] != new["directory"]
    assert len(store.discover()) == 2
    with pytest.raises(CheckpointError):
        publish(store, "A0-s6", attempt="A1", step=6)


def test_latest_means_latest_publication_not_highest_historical_step(store):
    publish(store, "old-step10", step=10)
    publish(store, "new-step6", attempt="A1", step=6)
    (store.root / "latest.json").write_text("broken")
    assert store.latest()["checkpoint_id"] == "new-step6"


def test_repeat_identical_publish_does_not_call_writer_again(store):
    first = publish(store)

    def forbidden(_):
        raise AssertionError("writer called twice")

    assert (
        store.publish(
            "C5",
            source_attempt_id="A0",
            step_num=5,
            world_size=2,
            metadata=metadata(),
            writer=forbidden,
        )
        == first
    )


def test_preflight_lists_compatibility_and_cleanup_errors(store):
    publish(store)
    expected = metadata()
    expected["code_hash"] = "b" * 64
    expected["data_hash"] = "c" * 64
    result = store.preflight(
        "C5", expected=expected, world_size=1, target_steps=5, cleanup_status="failed"
    )
    assert not result["valid"]
    fields = {item["field"] for item in result["errors"]}
    assert {"code_hash", "data_hash", "world_size", "target_steps", "cleanup_status"} <= fields
    good = store.preflight(
        "C5", expected=metadata(), world_size=2, target_steps=15, cleanup_status="succeeded"
    )
    assert good["valid"] and good["replay_from"] == 6
    assert len(good["fingerprint"]) == 64


def test_bad_paths_and_legacy_layout_are_rejected(store):
    for name in ["../elsewhere", "/tmp/other", ".pending", "bad/name"]:
        with pytest.raises(CheckpointError):
            store.open(name)
    legacy = store.root / "legacy"
    legacy.mkdir()
    (legacy / "manifest.json").write_text('{"schema":1}')
    with pytest.raises(CheckpointError):
        store.open("legacy")


def test_corrupt_latest_falls_back_to_previous_valid_checkpoint(store):
    publish(store)
    publish(store, "C6", step=6)
    (store.root / "C6/rank_0001/rng.pt").write_bytes(b"corrupt")
    assert store.latest()["checkpoint_id"] == "C5"


@pytest.mark.parametrize(
    ("boundary", "expected_step"),
    [
        pytest.param(1, 5, id="rank-0-only"),
        pytest.param(2, 5, id="both-ranks"),
        pytest.param(3, 5, id="cursor-written"),
        pytest.param(4, 5, id="manifest-pending"),
        pytest.param(5, 6, id="manifest-published"),
        pytest.param(6, 5, id="published-rank-corrupt"),
    ],
)
def test_assignment_two_checkpoint_boundaries(store, tmp_path, boundary, expected_step):
    publish(store)
    publish(store, "C6", step=6)
    # Replay each disk image using a genuine manifest and its matching payload.
    # Leave the latest pointer at C6, including for partial and corrupt images.
    candidate = store.root / "C6"
    complete = tmp_path / "complete-C6"
    candidate.rename(complete)
    candidate.mkdir()
    for name in ("rank_0000", "rank_0001", "cursor.json")[:boundary]:
        (complete / name).rename(candidate / name)
    if boundary >= 4:
        (complete / "manifest.json").rename(candidate / "manifest.pending")
    if boundary >= 5:
        (candidate / "manifest.pending").rename(candidate / "manifest.json")
    if boundary == 6:
        # Retain the byte count so only integrity verification detects the change.
        with (candidate / "rank_0001/rng.pt").open("r+b") as stream:
            stream.write(b"!")

    reopened = CheckpointStore(store.root.parent)
    assert reopened.latest()["step_num"] == expected_step
    assert [item["step_num"] for item in reopened.discover()] == (
        [5, 6] if expected_step == 6 else [5]
    )
