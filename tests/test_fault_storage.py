"""F04/F05 controlled faults against real files and the production publication boundary."""

import errno
import json
import os
from pathlib import Path

import pytest
from checkpoint_fixtures import create_store, metadata, publish, writer

import nano_verl.checkpoint_store as checkpoints
from nano_verl.checkpoint_store import CheckpointError, CheckpointStore


@pytest.fixture
def store(tmp_path):
    checkpoint_store = create_store(tmp_path)
    publish(checkpoint_store, "C5", step=5)
    return checkpoint_store


def preflight(store, name="C6", **changes):
    request = dict(expected=metadata(), world_size=2, target_steps=7, cleanup_status="succeeded")
    return store.preflight(name, **(request | changes))


def assert_only_c5_recoverable(store, expected_c5):
    reopened = CheckpointStore(store.root.parent)
    assert reopened.discover() == [expected_c5]
    assert reopened.open("C5") == expected_c5
    assert preflight(reopened, "C5")["replay_from"] == 6
    return reopened


def test_f04_f05_control_two_complete_checkpoints(store):
    c5 = store.open("C5")
    c6 = publish(store, "C6", step=6)
    reopened = CheckpointStore(store.root.parent)
    assert reopened.discover() == [c5, c6]
    assert reopened.open("C6") == c6
    plan = preflight(reopened)
    assert plan["valid"] and plan["errors"] == [] and plan["replay_from"] == 7


def test_f04_rank_one_interrupts_after_rank_zero_saved(store, fault_clock):
    c5 = store.open("C5")

    def interrupted(directory):
        writer(6, world=1)(directory)
        assert (directory / "rank_0000/optimizer.pt").is_file()
        assert not (directory / "rank_0001").exists()
        fault_clock("t_fault")
        raise OSError(errno.EIO, "Rank 1 interrupted before save")

    with pytest.raises(OSError, match="Rank 1 interrupted") as error:
        store.publish(
            "C6",
            source_attempt_id="A0",
            step_num=6,
            world_size=2,
            metadata=metadata(),
            writer=interrupted,
        )
    fault_clock("t_detect")
    assert error.value.errno == errno.EIO
    reopened = assert_only_c5_recoverable(store, c5)
    with pytest.raises(CheckpointError, match="published manifest missing"):
        reopened.open("C6")
    assert not preflight(reopened)["valid"]
    assert not list(store.root.glob(".pending-C6-*"))


@pytest.mark.parametrize("error_number", [errno.ENOSPC, errno.EACCES], ids=["enospc", "eacces"])
def test_f04_manifest_publication_error(store, monkeypatch, fault_clock, error_number):
    c5 = store.open("C5")
    manifest = store.root / "C6/manifest.json"
    replace = os.replace

    def fail_publication(src, dst):
        if Path(dst) == manifest:
            # All files, including the pending manifest, exist at the final path.
            assert Path(src).is_file() and (manifest.parent / "rank_0001/rng.pt").is_file()
            assert_only_c5_recoverable(store, c5)
            with pytest.raises(CheckpointError, match="published manifest missing"):
                CheckpointStore(store.root.parent).open("C6")
            fault_clock("t_fault")
            raise OSError(error_number, os.strerror(error_number), dst)
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_publication)
    with pytest.raises(OSError) as error:
        publish(store, "C6", step=6)
    fault_clock("t_detect")
    assert error.value.errno == error_number and Path(error.value.filename) == manifest
    reopened = assert_only_c5_recoverable(store, c5)
    with pytest.raises(CheckpointError, match="published manifest missing"):
        reopened.open("C6")
    assert not preflight(reopened)["valid"]
    assert not (store.root / "C6").exists() and not list(store.root.glob(".pending-C6-*"))


def test_f04_published_manifest_survives_lost_receipt(store, monkeypatch, fault_clock):
    c5 = store.open("C5")
    atomic_json = checkpoints.atomic_json
    latest = store.root / "latest.json"

    def lose_receipt(path, value):
        if path == latest:
            # The caller cannot infer whether C6 committed from this error.
            assert (store.root / "C6/manifest.json").is_file()
            fault_clock("t_fault")
            raise OSError(errno.EIO, "pointer write failed after manifest publication")
        return atomic_json(path, value)

    monkeypatch.setattr(checkpoints, "atomic_json", lose_receipt)
    with pytest.raises(OSError, match="after manifest publication"):
        publish(store, "C6", step=6)
    fault_clock("t_detect")
    assert json.loads(latest.read_bytes())["checkpoint_id"] == "C5"
    reopened = CheckpointStore(store.root.parent)
    c6 = reopened.open("C6")
    assert reopened.discover() == [c5, c6]
    assert preflight(reopened)["replay_from"] == 7

    def unexpected_write(_):
        pytest.fail("retry must recognize C6 without writing new rank files")

    retry = reopened.publish(
        "C6",
        source_attempt_id="A0",
        step_num=6,
        world_size=2,
        metadata=metadata(),
        writer=unexpected_write,
    )
    assert retry == c6


@pytest.mark.parametrize(
    ("component", "reason"),
    [("optimizer.pt", "missing/unsafe state file"), ("model.pt", "checkpoint integrity failure")],
    ids=["missing-optimizer", "equal-length-corruption"],
)
def test_f05_preflight_names_rejected_rank_state(store, fault_clock, component, reason):
    c5 = store.open("C5")
    publish(store, "C6", step=6)
    relative = f"rank_0001/{component}"
    path = store.root / "C6" / relative
    original = path.read_bytes()
    fault_clock("t_fault")
    if component == "optimizer.pt":
        path.unlink()
    else:
        path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        assert path.stat().st_size == len(original)
    reopened = CheckpointStore(store.root.parent)
    plan = preflight(reopened)
    assert not plan["valid"]
    fault_clock("t_detect")
    assert [item["field"] for item in plan["errors"]] == ["checkpoint"]
    message = plan["errors"][0]["message"]
    assert relative in message and reason in message
    with pytest.raises(CheckpointError) as error:
        reopened.open("C6")
    assert str(error.value) == message
    assert_only_c5_recoverable(store, c5)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("world_size", 1, "world_size differs"),
        ("code_hash", "b" * 64, "code_hash differs"),
        ("data_hash", "c" * 64, "data_hash differs"),
        ("target_steps", 6, "target must exceed checkpoint step"),
        ("target_steps", 5, "target must exceed checkpoint step"),
    ],
    ids=["world-size", "code", "data", "target-equal", "target-before"],
)
def test_f05_preflight_names_single_incompatible_field(store, fault_clock, field, value, reason):
    c5 = store.open("C5")
    c6 = publish(store, "C6", step=6)
    changes = (
        {"expected": {**metadata(), field: value}} if field.endswith("_hash") else {field: value}
    )
    fault_clock("t_fault")
    plan = preflight(store, **changes)
    assert not plan["valid"]
    fault_clock("t_detect")
    assert [item["field"] for item in plan["errors"]] == [field]
    assert reason in plan["errors"][0]["message"]
    assert CheckpointStore(store.root.parent).discover() == [c5, c6]
    assert preflight(store)["valid"]
