#!/usr/bin/env python3
"""Run the Tiny CPU delivery demonstration through the installed application."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from nano_verl.application import Application

CONFIG = {
    "model": {"kind": "tiny", "hidden_size": 8},
    "device": "cpu",
    "world_size": 2,
    "steps": 7,
    "prompts_per_step": 2,
    "group_size": 3,
    "max_new_tokens": 3,
    "checkpoint_every": 5,
    "phase_timeout_s": 30,
    "save_timeout_s": 45,
    "timeout_seconds": 30,
    "seed": 42,
}
BASELINE = "cpu-baseline"
DERIVED = "cpu-reward-format"
FIRST_REPLAYED_STEP = 6
FINAL_STEP = 15


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def cli(*args):
    entrypoint = Path(sys.executable).with_name("nano-verl")
    command = [str(entrypoint), *map(str, args)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    if result.returncode:
        raise RuntimeError(
            f"nano-verl {args[0]} failed ({result.returncode}): {result.stderr.strip()}"
        )
    return json.loads(result.stdout)


def wait_for(app, run, state, step):
    status = app.wait(run, timeout=240)
    require(
        (status["state"], status["completed_step"], status["cleanup_status"])
        == (state, step, "succeeded"),
        f"Unexpected terminal state for {run}: {status}",
    )
    require(
        {worker["rank"] for worker in status["workers"] if worker["device"] == "cpu"} == {0, 1},
        f"{run} did not report both CPU Ranks",
    )
    return status


def demonstrate(output, app):
    config_file = output / "tiny-cpu.json"
    save_json(config_file, CONFIG)
    validated = cli("validate", "--config", config_file)
    require(
        validated["valid"] and validated["dataset_rows"] > 0, "Tiny CPU input validation failed"
    )

    # The explicit local fault hook belongs to Application. Public commands handle recovery.
    original = app.start(
        CONFIG,
        run_id=BASELINE,
        fault_plan={"kind": "stale_ack", "step": 7, "rank": 1},
    )
    failed = wait_for(app, BASELINE, "failed", 6)
    require("update receipt" in failed["error"], f"Unexpected fault diagnosis: {failed['error']}")
    run_dir = app.path(BASELINE)
    (c5,) = [row for row in cli("checkpoints", "--run-dir", run_dir) if row["step_num"] == 5]
    command = [
        "resume",
        "--run-dir",
        run_dir,
        "--checkpoint",
        c5["checkpoint_id"],
        "--steps",
        FINAL_STEP,
    ]
    plan = cli(*command)
    require(
        (
            plan["valid"]
            and plan["completed_step"] == 6
            and plan["recoverable_step"] == 5
            and plan["replay_from"] == FIRST_REPLAYED_STEP
        ),
        "C5 recovery plan did not identify the old Step 6 and the replay boundary",
    )
    resumed = cli(*command, "--confirm", plan["confirmation_token"])
    require(
        resumed["attempt_id"] != original["attempt_id"],
        "Recovery must start a new Attempt",
    )
    recovered = wait_for(app, BASELINE, "completed", FINAL_STEP)
    require(
        recovered["attempt_id"] == resumed["attempt_id"]
        and recovered["source_checkpoint"]["checkpoint_id"] == c5["checkpoint_id"],
        "The active Attempt does not point to C5",
    )
    snapshot = recovered["snapshot_id"]
    metrics = cli(
        "trace",
        "--run-dir",
        run_dir,
        "--snapshot",
        snapshot,
        "--attempt",
        resumed["attempt_id"],
        "--kind",
        "metrics",
        "--json",
    )["records"]
    replayed = [row["step_num"] for row in metrics]
    require(
        replayed == list(range(FIRST_REPLAYED_STEP, FINAL_STEP + 1)),
        f"Unexpected Steps in resumed Attempt: {replayed}",
    )
    trace_args = ["--step", FIRST_REPLAYED_STEP, "--json"]
    current = cli("trace", "--run-dir", run_dir, "--snapshot", snapshot, *trace_args)
    history = cli(
        "trace",
        "--run-dir",
        run_dir,
        "--snapshot",
        snapshot,
        "--attempt",
        original["attempt_id"],
        *trace_args,
    )
    for page, attempt, validity in [
        (current, resumed["attempt_id"], "current"),
        (history, original["attempt_id"], "historical"),
    ]:
        require(
            len(page["records"]) == CONFIG["prompts_per_step"] * CONFIG["group_size"]
            and {row["attempt_id"] for row in page["records"]} == {attempt}
            and {row["validity"] for row in page["records"]} == {validity},
            f"Step 6 was not preserved for {attempt} with validity {validity}",
        )

    selected = current["records"][0]
    group = [row for row in current["records"] if row["group_id"] == selected["group_id"]]
    require(len(group) == CONFIG["group_size"], "Expected a complete answer group")
    for row in group:
        require(
            row["record_status"] == "complete"
            and row["sampling_version"] == FIRST_REPLAYED_STEP - 1
            and len(row["token_ids"]) == len(row["response_mask"]) == len(row["old_logprob"])
            and all(
                probability is not None
                for mask, probability in zip(row["response_mask"], row["old_logprob"], strict=True)
                if mask
            ),
            "Sample record has incomplete or misaligned Token data",
        )
    save_json(output / "sample-group.json", group)
    save_json(output / "step-6-history.json", history)

    archive = output / "baseline.zip"
    cli("export", "--run-dir", run_dir, "--snapshot", snapshot, "--destination", archive)
    archived_current = cli("trace", "--archive", archive, *trace_args)
    archived_history = cli(
        "trace", "--archive", archive, "--attempt", original["attempt_id"], *trace_args
    )
    require(
        archived_current == current and archived_history == history,
        "Offline trace differs from the fixed live snapshot",
    )
    with zipfile.ZipFile(archive) as export:
        require(
            not any(
                name.endswith((".pt", ".safetensors", "ray.auth")) for name in export.namelist()
            ),
            "Export contains weights or a Ray authentication file",
        )

    baseline_config = (run_dir / "config.json").read_bytes()
    draft_path = output / "reward-format.json"
    draft = cli(
        "derive",
        "--run-dir",
        run_dir,
        "--changes",
        '{"reward_rule":"numeric_format"}',
        "--description",
        "Compare exactly one reward rule",
        "--destination",
        draft_path,
    )
    require(
        draft["baseline_run_id"] == BASELINE
        and [change["field"] for change in draft["changes"]] == ["reward_rule"],
        "Expected a single reward-rule difference",
    )
    multi_factor = cli(
        "derive",
        "--run-dir",
        run_dir,
        "--changes",
        '{"reward_rule":"numeric_format","seed":43}',
        "--description",
        "Inspect a two-factor draft without launching it",
        "--destination",
        output / "two-factor-draft.json",
    )
    require(multi_factor["multi_factor"], "Draft with two changed factors was not flagged")
    variant = cli("train", "--config", draft_path, "--output", app.root, "--run-id", DERIVED)
    derived = wait_for(app, DERIVED, "completed", CONFIG["steps"])
    provenance = json.loads((app.path(DERIVED) / "run.json").read_text())["provenance"]
    require(
        derived["attempt_id"] == variant["attempt_id"]
        and provenance["baseline_run_id"] == BASELINE
        and (run_dir / "config.json").read_bytes() == baseline_config
        and app.status(BASELINE)["snapshot_id"] == snapshot,
        "Derived training did not preserve the baseline and provenance",
    )
    return {
        "scope": "Tiny CPU / Ray / Gloo",
        "seed": CONFIG["seed"],
        "world_size": CONFIG["world_size"],
        "model_sha256": validated["metadata"]["model_hash"],
        "data_sha256": validated["metadata"]["data_hash"],
        "dataset_rows": validated["dataset_rows"],
        "baseline": {
            "run_id": BASELINE,
            "failed_attempt": original["attempt_id"],
            "fault": "stale_ack",
            "fault_step": 7,
            "completed_before_failure": failed["completed_step"],
            "checkpoint_id": c5["checkpoint_id"],
            "checkpoint_step": plan["recoverable_step"],
            "replay_from": plan["replay_from"],
            "completed_after_recovery": recovered["completed_step"],
            "replayed_steps": replayed,
            "resumed_attempt": resumed["attempt_id"],
            "cleanup_status": recovered["cleanup_status"],
        },
        "sample": {
            key: selected[key]
            for key in (
                "group_id",
                "sample_id",
                "prompt_id",
                "step_num",
                "reward",
                "group_mean",
                "group_std",
                "advantage",
                "sample_valid_tokens",
                "rollout_rank",
                "update_rank",
            )
        },
        "export": {
            "snapshot_id": snapshot,
            "archive": archive.name,
            "current_and_historical_queries_match": True,
        },
        "derived": {
            "run_id": DERIVED,
            "attempt_id": variant["attempt_id"],
            "baseline_run_id": provenance["baseline_run_id"],
            "completed_step": derived["completed_step"],
            "changes": draft["changes"],
            "multi_factor_draft_flagged": multi_factor["multi_factor"],
            "cleanup_status": derived["cleanup_status"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="empty or new local directory")
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), f"Choose an empty output directory: {output}")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        RAY_USAGE_STATS_ENABLED="0",
        RAY_ENABLE_UV_RUN_RUNTIME_ENV="0",
        OMP_NUM_THREADS="1",
    )
    app = Application(output / "runs")
    try:
        summary = demonstrate(output, app)
    except (Exception, KeyboardInterrupt) as error:
        for run in app.list_runs():
            try:
                if run.get("state") in {"queued", "running", "stopping"}:
                    app.stop(run["run_id"], attempt_id=run["attempt_id"])
                    app.wait(run["run_id"], timeout=100)
            except Exception as cleanup_error:
                error.add_note(f"Could not confirm demo cleanup: {cleanup_error}")
        raise
    save_json(output / "demo-summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
