"""Full local-input checks must fail before creating any Run or runtime."""

import json

import pytest

from nano_verl.application import Application
from nano_verl.cli import main
from nano_verl.config import TrainConfig
from nano_verl.inputs import validate_inputs


def test_cli_validate_scans_the_last_dataset_row(tmp_path, capsys):
    data = tmp_path / "data.jsonl"
    data.write_text(
        "".join(
            json.dumps({"id": str(i), "prompt": "1+1=", "answer": "2"}) + "\n" for i in range(100)
        )
        + '{"prompt":"","answer":"2"}\n'
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"data_path": str(data)}))
    assert main(["validate", "--config", str(config)]) == 1
    assert "dataset record 100 needs a non-empty prompt" in capsys.readouterr().err


def test_invalid_local_model_never_creates_run(tmp_path):
    app = Application(tmp_path / "runs")
    with pytest.raises(ValueError, match="local"):
        app.start({"model": {"kind": "hf", "path": "a-remote-repository-id"}}, run_id="invalid")
    assert not (app.root / "invalid").exists()


def test_full_prompt_and_record_budgets_checked_before_training(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"prompt": "1" * 100, "answer": "1"}) + "\n")
    with pytest.raises(ValueError, match="max_prompt_tokens"):
        validate_inputs(TrainConfig.from_dict({"data_path": str(data), "max_prompt_tokens": 50}))
    with pytest.raises(ValueError, match="record budget"):
        validate_inputs(TrainConfig.from_dict({"prompts_per_step": 4096, "group_size": 64}))


def test_tiny_metadata_is_stable_and_all_rows_are_counted():
    prepared = validate_inputs(TrainConfig.from_dict({"world_size": 1}))
    repeated = validate_inputs(TrainConfig.from_dict({"world_size": 1}))
    assert prepared["metadata"] == repeated["metadata"]
    assert prepared["dataset_rows"] == len(prepared["dataset"]) > 0
    assert all(
        len(prepared["metadata"][field]) == 64
        for field in ["code_hash", "data_hash", "model_hash", "tokenizer_hash", "config_hash"]
    )
