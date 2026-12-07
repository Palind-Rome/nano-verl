"""Small, deterministic rank-state files accepted by the production checkpoint store."""

import json

from nano_verl.checkpoint_store import CheckpointStore
from nano_verl.record_store import RecordStore


def create_store(tmp_path):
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
