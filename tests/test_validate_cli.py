"""Validate must inspect the entire local JSONL file without creating a Run."""

import hashlib
import json

import pytest

from nano_verl.cli import main


@pytest.fixture
def validate_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data.jsonl"
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"world_size": 1, "max_prompt_tokens": 8, "data_path": str(data)}),
        encoding="utf-8",
    )
    rows = [json.dumps({"id": str(i), "prompt": "1+1=", "answer": "2"}) for i in range(100)]

    def validate(last_line):
        data.write_text("\n".join([*rows, last_line]) + "\n", encoding="utf-8")
        return main(["validate", "--config", str(config)])

    return validate


def test_cli_accepts_full_dataset_and_reports_its_fingerprint(validate_dataset, tmp_path, capsys):
    assert validate_dataset('{"id":"last","prompt":"12345678","answer":"8"}') == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    report = json.loads(captured.out)
    assert report["valid"] is True
    assert report["dataset_rows"] == 101
    expected_hash = hashlib.sha256((tmp_path / "data.jsonl").read_bytes()).hexdigest()
    assert report["metadata"]["data_hash"] == expected_hash
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    ("last_line", "diagnostic"),
    [
        pytest.param("{", "line 101", id="invalid-json"),
        pytest.param(
            '{"id":"last","prompt":"   ","answer":"2"}',
            "dataset record 100 needs a non-empty prompt",
            id="whitespace-only-prompt",
        ),
        pytest.param(
            '{"id":"0","prompt":"2+2=","answer":"4"}', "duplicate id", id="duplicate-first-id"
        ),
        pytest.param(
            '{"id":"last","prompt":"123456789","answer":"9"}',
            "max_prompt_tokens",
            id="token-budget",
        ),
    ],
)
def test_cli_rejects_invalid_final_record(
    validate_dataset, tmp_path, capsys, last_line, diagnostic
):
    assert validate_dataset(last_line) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    error = json.loads(captured.err)
    assert error["error"] == "ValueError"
    assert diagnostic in error["message"]
    assert not (tmp_path / "runs").exists()
