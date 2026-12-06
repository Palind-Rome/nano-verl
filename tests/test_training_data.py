"""Complete-group and trace contracts using fixed tensors and actual local sampling."""

import copy
import json

import pytest
import torch

from nano_verl.config import TrainConfig
from nano_verl.derivation import derive_configuration, resume_configuration
from nano_verl.protocol import RequestToken
from nano_verl.rewards import reward_rule
from nano_verl.training_data import (
    assign_updates,
    build_step_rows,
    capture_failure_records,
    merge_and_score,
    partition_indices,
)

TOKEN = RequestToken("R1", "A1", 6, 5, "rollout-6")


def rows(p=1, g=4, w=2):
    return build_step_rows(
        [{"id": "p1", "prompt": "1+0=", "answer": "1"}],
        0,
        token=TOKEN,
        prompts_per_step=p,
        group_size=g,
        world_size=w,
    )


def output(all_rows, indices, lengths, rank, responses=None):
    width = max(lengths) + 2
    ids = torch.zeros((len(indices), width), dtype=torch.long)
    attention = torch.zeros_like(ids)
    mask = torch.zeros((len(indices), width - 1), dtype=torch.bool)
    for r, n in enumerate(lengths):
        ids[r, : 2 + n] = torch.tensor([1, 4, *([7] * (n - 1)), 2])
        attention[r, : 2 + n] = 1
        mask[r, 1 : 1 + n] = True
    return {
        "token": TOKEN.to_dict(),
        "rank": rank,
        "policy_version": 5,
        "pad_token_id": 0,
        "input_ids": ids,
        "attention_mask": attention,
        "response_mask": mask,
        "old_log_probs": torch.full(mask.shape, -0.5),
        "prompt_lengths": [2] * len(indices),
        "rows": [copy.deepcopy(all_rows[i]) for i in indices],
        "responses": responses or ["1" if i < 2 else "0" for i in indices],
    }


def merged(all_rows, outputs, g=4, w=2):
    return merge_and_score(outputs, token=TOKEN, expected_rows=all_rows, group_size=g, world_size=w)


def test_group_crosses_ranks_and_retains_token_alignment():
    expected = rows()
    outputs = [output(expected, [0, 2], [1, 1], 0), output(expected, [1, 3], [3, 3], 1)]
    batch, traces = merged(expected, outputs)
    shards, total = assign_updates(batch, traces, 2)
    assert total == 8
    assert [int(x["response_mask"].sum()) for x in shards] == [2, 6]
    by_id = {r["sample_id"]: r for r in traces}
    for i in range(4):
        row = by_id[f"S{i:06d}"]
        assert row["group_mean"] == row["group_std"] == 0.5
        assert row["advantage"] == pytest.approx(1 if i < 2 else -1)
        assert len(row["token_ids"]) == len(row["response_mask"]) == len(row["old_logprob"])
        assert row["old_logprob"][0] is None and row["response_mask"][0] == 0
        assert row["loss_scale"] == 0.25
        assert row["sample_valid_tokens"] == sum(row["response_mask"])
        assert all(
            prob is None or flag
            for prob, flag in zip(row["old_logprob"], row["response_mask"], strict=True)
        )
    json.dumps(traces, allow_nan=False)


def test_p2_g3_w2_is_valid_and_p3_g3_w2_is_rejected():
    expected = rows(p=2, g=3, w=2)
    outputs = [output(expected, [0, 1, 3], [1, 2, 1], 0), output(expected, [2, 4, 5], [2, 1, 3], 1)]
    _, traces = merged(expected, outputs, g=3)
    assert len(traces) == 6 and len({r["group_id"] for r in traces}) == 2
    with pytest.raises(ValueError, match=r"P\*G"):
        rows(p=3, g=3, w=2)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "old-attempt",
        "wrong-version",
        "wrong-request",
        "wrong-group",
        "wrong-prompt",
        "wrong-mask",
        "wrong-shape",
        "nonfinite",
        "duplicate-rank",
    ],
)
def test_invalid_batch_is_rejected_before_scoring(fault):
    expected = rows()
    outputs = [output(expected, [0, 1], [1, 2], 0), output(expected, [2, 3], [2, 1], 1)]
    second = outputs[1]
    if fault == "missing":
        second["rows"].pop()
    elif fault == "duplicate":
        second["rows"][0] = copy.deepcopy(outputs[0]["rows"][0])
    elif fault == "old-attempt":
        second["rows"][0]["attempt_id"] = "A0"
    elif fault == "wrong-version":
        second["policy_version"] = 4
    elif fault == "wrong-request":
        second["token"]["request_id"] = "different"
    elif fault == "wrong-group":
        second["rows"][0]["group_id"] = "unknown"
    elif fault == "wrong-prompt":
        second["rows"][0]["prompt"] = "tampered"
    elif fault == "wrong-mask":
        second["response_mask"][0, 0] = True
    elif fault == "wrong-shape":
        second["old_log_probs"] = second["old_log_probs"][:, :1]
    elif fault == "nonfinite":
        second["old_log_probs"][0, 1] = float("nan")
    else:
        second["rank"] = 0
    with pytest.raises(ValueError):
        merged(expected, outputs)


def test_group_statistics_are_order_independent_and_zero_variance_is_zero():
    expected = rows()
    _, one = merged(
        expected, [output(expected, [0, 1], [1, 2], 0), output(expected, [2, 3], [1, 2], 1)]
    )
    _, two = merged(
        expected, [output(expected, [3, 0], [2, 1], 1), output(expected, [2, 1], [1, 2], 0)]
    )
    assert {r["sample_id"]: r["advantage"] for r in one} == {
        r["sample_id"]: r["advantage"] for r in two
    }
    _, equal = merged(
        expected,
        [
            output(expected, [0, 1], [1, 2], 0, ["1", "1"]),
            output(expected, [2, 3], [1, 2], 1, ["1", "1"]),
        ],
    )
    assert all(r["advantage"] == 0 for r in equal)


def test_assignment_changes_only_physical_placement():
    expected = rows()
    batch, traces = merged(
        expected, [output(expected, [0, 1], [3, 3], 0), output(expected, [2, 3], [1, 1], 1)]
    )
    before = {
        r["sample_id"]: (r["group_id"], r["token_ids"][:], r["old_logprob"][:], r["advantage"])
        for r in traces
    }
    shards, total = assign_updates(batch, traces, 2, "tokens")
    assert sum(x["input_ids"].shape[0] for x in shards) == 4 and total == 8
    assert any(r["rollout_rank"] != r["update_rank"] for r in traces)
    assert {
        r["sample_id"]: (r["group_id"], r["token_ids"], r["old_logprob"], r["advantage"])
        for r in traces
    } == before
    with pytest.raises(ValueError):
        partition_indices([2, 3], 2, "unknown")


def test_rules_and_derivation_preserve_baseline():
    baseline = TrainConfig.from_dict({}).to_dict()
    before = copy.deepcopy(baseline)
    draft = derive_configuration(
        baseline,
        {"reward_rule": "exact_match"},
        baseline_run_id="base",
        description="only reward changes",
        code_hash="a" * 64,
    )
    assert baseline == before
    assert draft["baseline_run_id"] == "base" and not draft["multi_factor"]
    assert draft["changes"] == [
        {"field": "reward_rule", "before": "numeric_answer", "after": "exact_match"}
    ]
    assert reward_rule("numeric_answer")("1.0", "1") == 1
    assert reward_rule("exact_match")("1.0", "1") == 0
    assert reward_rule("numeric_format")("2", "1") == 1
    with pytest.raises(ValueError):
        resume_configuration(baseline, {"reward_rule": "exact_match"})
    assert (
        resume_configuration(baseline, {"steps": 20}).compatibility_hash()
        == TrainConfig.from_dict(baseline).compatibility_hash()
    )
    multi = derive_configuration(
        baseline,
        {"learning_rate": 0.01, "group_size": 8},
        baseline_run_id="base",
        description="two changes",
        code_hash="a" * 64,
    )
    assert multi["multi_factor"] and len(multi["changes"]) == 2


def test_capture_budget_failure_preserves_explicit_missing_fields(tmp_path):
    from nano_verl.record_store import RecordStore

    token = RequestToken("R1", "A0", 1, 0, "rollout-1")
    expected = build_step_rows(
        [{"id": "p", "prompt": "1+0=", "answer": "1"}],
        0,
        token=token,
        prompts_per_step=1,
        group_size=2,
        world_size=1,
    )
    packed = output(expected, [0, 1], [1, 1], 0)
    packed["token"], packed["policy_version"] = token.to_dict(), 0
    with pytest.raises(ValueError, match="budget") as failure:
        merge_and_score(
            [packed],
            token=token,
            expected_rows=expected,
            group_size=2,
            world_size=1,
            max_trace_tokens=1,
        )
    diagnostics = capture_failure_records(expected, failure.value)
    store = RecordStore.create(tmp_path / "run", run_id="R1")
    store.begin_attempt("A0")
    store.prepare_step("A0", 1, samples=diagnostics, metrics={"record_status": "incomplete"})
    store.finish_attempt("A0", "failed", reason="capture failed")
    assert store.query(step_num=1)["missing_reason"] == "step_uncommitted"
    prepared = next(e for e in store.iter_snapshot() if e["kind"] == "step_prepared")
    assert prepared["samples"][0]["record_status"] == "incomplete"
    assert "old_logprob" in prepared["samples"][0]["missing_fields"]
    assert "reward" not in prepared["samples"][0]


@pytest.mark.integration
def test_trace_serialization_uses_actual_generated_tokens():
    from nano_verl.models import build_model, build_tokenizer, generate_rollout, response_log_probs

    cfg = TrainConfig.from_dict(
        {
            "world_size": 1,
            "prompts_per_step": 1,
            "group_size": 2,
            "model": {"kind": "tiny", "hidden_size": 8},
        }
    )
    model = build_model(cfg.to_dict()).eval()
    tokenizer = build_tokenizer(cfg.to_dict())
    expected = rows(p=1, g=2, w=1)
    generated = generate_rollout(
        model, tokenizer, [r["prompt"] for r in expected], max_new_tokens=3
    )
    old = response_log_probs(model, generated["input_ids"], generated["attention_mask"]).detach()
    packed = {
        **generated,
        "old_log_probs": old,
        "rows": expected,
        "rank": 0,
        "policy_version": 5,
        "token": TOKEN.to_dict(),
        "pad_token_id": tokenizer.pad_token_id,
    }
    batch, traces = merged(expected, [packed], g=2, w=1)
    assign_updates(batch, traces, 1)
    for row in traces:
        generated_ids = [
            token
            for token, active in zip(row["token_ids"], row["response_mask"], strict=True)
            if active
        ]
        assert tokenizer.decode(generated_ids) == row["response"]
        assert row["record_status"] == "complete" and row["missing_fields"] == []
