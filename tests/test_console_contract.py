"""Design-fixture invariants; deliberately not model-training evidence."""

import json
from pathlib import Path

import pytest


def test_assignment2_s3_contract_is_explicitly_synthetic():
    fixture = json.loads((Path(__file__).parent / "fixtures" / "console_design.json").read_text())
    assert fixture["evidence_kind"] == "design-fixture"
    rows = fixture["rows"]
    sample = rows[2]
    assert [r["reward"] for r in rows] == [1, 1, 0, 0]
    assert sample["sample_id"] == "S3" and sample["reward"] == 0
    assert sample["advantage"] == pytest.approx(-1, abs=3e-8)
    assert sample["group_mean"] == sample["group_std"] == 0.5
    assert (sample["rollout_rank"], sample["update_rank"]) == (1, 0)
    assert sample["response_mask"] == [0, 0, 1, 0] and sample["old_logprob"][2] == -0.69
    assert (
        sample["sample_valid_tokens"],
        sample["rank_valid_tokens"],
        sample["global_valid_tokens"],
    ) == (1, 2, 8)
    assert sample["loss_scale"] == sample["world_size"] / sample["global_valid_tokens"] == 0.25
    assert fixture["status"]["design_fixture"] is True
    assert fixture["status"]["source_checkpoint"]["step_num"] == 5


def test_static_assets_do_not_load_design_data():
    root = Path(__file__).parents[1] / "src" / "nano_verl" / "static"
    for path in root.iterdir():
        text = path.read_text()
        assert "console_design.json" not in text
        assert "innerHTML" not in text
    html = (root / "index.html").read_text()
    for field in [
        "attempt-choice",
        "trace-step",
        "trace-group",
        "trace-sample",
        "trace-request",
        "attempts-body",
        "group-body",
        "token-body",
        "sample-missing",
        "connection",
        "preflight-details",
        "confirm-resume",
    ]:
        assert f'id="{field}"' in html
