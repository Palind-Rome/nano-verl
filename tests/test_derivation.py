"""Configuration-only derivation keeps the baseline and rejects algorithm resumes."""

import json

import pytest

from nano_verl.cli import main
from nano_verl.config import TrainConfig
from nano_verl.derivation import resume_configuration
from nano_verl.record_store import RecordStore


def test_cli_derive_preserves_baseline_and_refuses_overwrite(tmp_path, capsys):
    run = tmp_path / "runs" / "base"
    RecordStore.create(run, run_id="base")
    config = TrainConfig.from_dict(
        {
            "model": {"kind": "tiny", "hidden_size": 8},
            "world_size": 1,
            "device": "cpu",
            "steps": 1,
            "prompts_per_step": 1,
            "group_size": 2,
            "max_new_tokens": 2,
        }
    ).to_dict()
    (run / "config.json").write_text(json.dumps(config))
    before = (run / "config.json").read_bytes()
    destination = tmp_path / "variant.json"
    arguments = [
        "derive",
        "--run-dir",
        str(run),
        "--changes",
        '{"reward_rule": "exact_match"}',
        "--description",
        "compare reward rules",
        "--destination",
        str(destination),
    ]

    assert main(arguments) == 0
    result = json.loads(capsys.readouterr().out)
    draft = json.loads(destination.read_text())
    assert result["destination"] == str(destination.resolve())
    assert draft["baseline_run_id"] == "base"
    assert draft["description"] == "compare reward rules"
    assert draft["changes"] == [
        {"field": "reward_rule", "before": "numeric_answer", "after": "exact_match"}
    ]
    assert draft["multi_factor"] is False
    assert draft["config"]["reward_rule"] == "exact_match"
    assert (run / "config.json").read_bytes() == before

    assert main(arguments) == 1
    assert "FileExistsError" in capsys.readouterr().err
    assert (run / "config.json").read_bytes() == before


def test_resume_rejects_reward_change_and_accepts_runtime_control():
    saved = TrainConfig.from_dict({}).to_dict()
    with pytest.raises(ValueError, match="runtime control"):
        resume_configuration(saved, {"reward_rule": "exact_match"})
    resumed = resume_configuration(saved, {"steps": 20})
    assert resumed.steps == 20
    assert resumed.compatibility_hash() == TrainConfig.from_dict(saved).compatibility_hash()
