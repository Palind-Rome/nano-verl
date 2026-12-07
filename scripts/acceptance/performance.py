"""Generate labelled synthetic scale data and measure real loopback HTTP reads."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import time
from pathlib import Path

import httpx

from nano_verl._record_journal import canonical, sync_directory
from nano_verl.lifecycle_io import write_json
from nano_verl.record_store import RecordStore
from scripts.acceptance.support import (
    console,
    distribution,
    environment,
    execution,
    instant,
    save_evidence,
    source_revision,
)


def fixture_rows(step, tokens=64):
    if tokens < 8:
        raise ValueError("fixture token width must be at least 8")
    prefix = tokens // 4
    response = tokens // 2
    return [
        {
            "schema_version": 2,
            "prompt_id": "P0",
            "group_id": "G0",
            "sample_id": f"S{i}",
            "prompt": "Synthetic benchmark prompt",
            "answer": "fixture",
            "response": f"Synthetic answer {i}",
            "sampling_version": step - 1,
            "rollout_rank": i // 2,
            "update_rank": i % 2,
            "token_ids": [
                1,
                *[(index % 90) + 4 for index in range(prefix + response - 1)],
                *([0] * (tokens - prefix - response)),
            ],
            "attention_mask": [1] * (prefix + response) + [0] * (tokens - prefix - response),
            "response_mask": [0] * prefix + [1] * response + [0] * (tokens - prefix - response),
            "old_logprob": [None] * prefix
            + [-3.25] * response
            + [None] * (tokens - prefix - response),
            "reward": float(i < 2),
            "group_mean": 0.5,
            "group_std": 0.5,
            "advantage": (0.5 if i < 2 else -0.5) / (0.5 + 1e-8),
            "epsilon": 1e-8,
            "sample_valid_tokens": response,
            "rank_valid_tokens": 2 * response,
            "global_valid_tokens": 4 * response,
            "world_size": 2,
            "loss_scale": 2 / (4 * response),
            "record_status": "complete",
            "missing_fields": [],
            "reward_rule": "synthetic-fixture-only",
        }
        for i in range(4)
    ]


def fixture_payloads(steps, tokens):
    attempt = "fixture-A0"
    yield {
        "kind": "attempt_started",
        "attempt_id": attempt,
        "source_checkpoint": None,
        "metadata": {"evidence_kind": "synthetic-performance-fixture"},
    }
    for step in range(1, steps + 1):
        for event in ["stage_enter", "stage_exit"]:
            yield {
                "kind": "event",
                "attempt_id": attempt,
                "event": event,
                "step_num": step,
                "details": {
                    "stage": "synthetic-fixture",
                    "request_id": f"fixture-{step}",
                    "rank": None,
                    "process_id": 0,
                    "local_seq": step * 2 + (event == "stage_exit"),
                    "monotonic_ns": step * 1000,
                    "duration_s": 0.0,
                },
            }
        yield {
            "kind": "step_prepared",
            "attempt_id": attempt,
            "step_num": step,
            "samples": fixture_rows(step, tokens),
            "metrics": {"step": step, "loss": 0.1, "reward_mean": 0.5},
        }
        yield {
            "kind": "step_committed",
            "attempt_id": attempt,
            "step_num": step,
            "evidence": {"fixture": True},
        }
    yield {"kind": "attempt_finished", "attempt_id": attempt, "state": "completed", "reason": None}


def generate(root, runs=100, steps=1000, tokens=64):
    root = Path(root).resolve()
    if min(runs, steps) < 1 or tokens < 8:
        raise ValueError("positive scale and token width >=8 required")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("generate requires an empty dedicated fixture root")
    root.mkdir(parents=True, exist_ok=True)
    recipe = {
        "kind": "synthetic-performance-fixture",
        "version": 1,
        "runs": runs,
        "steps_per_run": steps,
        "samples_per_step": 4,
        "tokens_per_sample": tokens,
        "seed": 42,
    }
    start = time.perf_counter()
    for index in range(runs):
        run_id = f"perf-{index:03d}"
        records = RecordStore.create(root / run_id, run_id=run_id)
        # Offline fixture creation batches disk writes. It is NOT the production
        # commit path and is never presented as durability/training evidence.
        digest = records._journal.genesis
        journal = records.path / "record-log" / "00000001.jsonl"
        with journal.open("xb") as stream:
            for sequence, payload in enumerate(fixture_payloads(steps, tokens), 1):
                frame = records._journal.frame(sequence, digest, payload)
                stream.write(canonical(frame) + b"\n")
                digest = frame["digest"]
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(journal.parent)
        records.rebuild_index()  # Validate every real frame through the production reader.
        assert records.summary()["completed_step"] == steps
        write_json(
            records.path / "config.json",
            {
                "world_size": 2,
                "steps": steps,
                "group_size": 4,
                "prompts_per_step": 1,
                "event_limit": 10000,
            },
        )
        write_json(
            records.path / "status.json",
            {
                "state": "completed",
                "phase": "idle",
                "cleanup_status": "succeeded",
                "created_at": float(index),
                "step": steps,
                "total_steps": steps,
                "benchmark_fixture": True,
            },
        )
        write_json(records.path / "run.json", {"provenance": recipe})
        if (index + 1) % 10 == 0:
            print(
                json.dumps({"generated_runs": index + 1, "elapsed_s": time.perf_counter() - start}),
                flush=True,
            )
    write_json(
        root / "benchmark.json", {**recipe, "generation_seconds": time.perf_counter() - start}
    )
    return recipe


def inspect_fixture(root):
    root = Path(root).resolve()
    recipe = json.loads((root / "benchmark.json").read_text())
    if recipe.get("kind") != "synthetic-performance-fixture" or recipe.get("version") != 1:
        raise ValueError("explicit synthetic fixture metadata is required")
    paths = sorted(root.glob("perf-*"))
    if len(paths) != recipe["runs"]:
        raise ValueError("fixture Run count differs from its manifest")
    for path in paths:
        records = RecordStore(path)
        if records.summary()["completed_step"] != recipe["steps_per_run"]:
            raise ValueError("fixture Step count differs from its manifest")
        if len(records.query(step_num=recipe["steps_per_run"])["records"]) != 4:
            raise ValueError("fixture sample count mismatch")
    return recipe


def scenario(index, rng, recipe):
    run = f"perf-{rng.randrange(recipe['runs']):03d}"
    step = rng.randrange(1, recipe["steps_per_run"] + 1)
    kind = ["sample-pages", "metrics-page", "events", "run-list"][index % 4]
    return kind, run, step


def measure_one(client, address, item, recipe):
    kind, run, step = item
    before = time.perf_counter()
    error = None
    pages = 0
    try:
        if kind == "sample-pages":
            parameters = {"step_num": step, "limit": 2}
            response = client.get(address + f"/api/runs/{run}/samples", params=parameters)
            response.raise_for_status()
            first = response.json()
            pages += 1
            if len(first["records"]) != 2 or not first["next_cursor"]:
                raise ValueError("first sample page is incomplete")
            parameters["cursor"] = first["next_cursor"]
            response = client.get(address + f"/api/runs/{run}/samples", params=parameters)
            response.raise_for_status()
            second = response.json()
            pages += 1
            if second["snapshot_id"] != first["snapshot_id"] or second["next_cursor"]:
                raise ValueError("pagination mixed snapshots")
            rows = first["records"] + second["records"]
            if (
                len(rows) != 4
                or {r["sample_id"] for r in rows} != {f"S{i}" for i in range(4)}
                or any(r["step_num"] != step for r in rows)
            ):
                raise ValueError("pagination identity mismatch")
        elif kind == "metrics-page":
            response = client.get(address + f"/api/runs/{run}/metrics", params={"limit": 50})
            response.raise_for_status()
            page = response.json()
            pages += 1
            if len(page["records"]) != min(50, recipe["steps_per_run"]):
                raise ValueError("metrics page incomplete")
        elif kind == "events":
            response = client.get(
                address + f"/api/runs/{run}/events", params={"request_id": f"fixture-{step}"}
            )
            response.raise_for_status()
            page = response.json()
            pages += 1
            if len(page["records"]) != 2 or any(
                r["details"]["request_id"] != f"fixture-{step}" for r in page["records"]
            ):
                raise ValueError("event filter mismatch")
        else:
            response = client.get(address + "/api/runs")
            response.raise_for_status()
            page = response.json()
            pages += 1
            if len(page["runs"]) != recipe["runs"]:
                raise ValueError("Run listing incomplete")
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    return {
        "kind": kind,
        "run_id": run,
        "step_num": step,
        "seconds": time.perf_counter() - before,
        "http_responses": pages,
        "error": error,
    }


def benchmark(address, recipe, *, count=200, concurrency=1, warmup=20, seed=42):
    if count < 4 or concurrency < 1 or warmup < 0:
        raise ValueError("invalid request/concurrency/warmup counts")
    rng = random.Random(seed)
    with httpx.Client(
        trust_env=False,
        timeout=10,
        limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency),
    ) as client:
        warm = [
            measure_one(client, address, scenario(i, rng, recipe), recipe) for i in range(warmup)
        ]
        if any(r["error"] for r in warm):
            raise RuntimeError(f"warmup failed: {warm}")
        jobs = [scenario(i, rng, recipe) for i in range(count)]
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            observations = list(
                pool.map(lambda item: measure_one(client, address, item, recipe), jobs)
            )
        elapsed = time.perf_counter() - started
    grouped = {
        kind: distribution([r["seconds"] for r in observations if r["kind"] == kind])
        for kind in sorted({r["kind"] for r in observations})
    }
    return {
        "concurrency": concurrency,
        "warmup_operations": warmup,
        "measured_operations": count,
        "http_responses": sum(r["http_responses"] for r in observations),
        "elapsed_s": elapsed,
        "per_operation": grouped,
        "all": distribution([r["seconds"] for r in observations]),
        "failed_operations": [r for r in observations if r["error"]],
        "observations": observations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("generate")
    create.add_argument("--root", required=True)
    create.add_argument("--runs", type=int, default=100)
    create.add_argument("--steps", type=int, default=1000)
    create.add_argument("--tokens", type=int, default=64)
    bench = sub.add_parser("http")
    bench.add_argument("--root", required=True)
    bench.add_argument("--output", required=True)
    bench.add_argument("--requests", type=int, default=500)
    bench.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if args.command == "generate":
        print(json.dumps(generate(args.root, args.runs, args.steps, args.tokens)))
        return
    commit = source_revision()
    started = instant()
    recipe = inspect_fixture(args.root)
    if recipe["runs"] != 100 or recipe["steps_per_run"] != 1000:
        raise ValueError("formal performance evidence requires exactly 100 Runs x 1000 Steps")
    output = Path(args.output).resolve()
    if Path(args.root).resolve() == output or Path(args.root).resolve() in output.parents:
        raise ValueError("keep reports outside the fixture root")
    if args.requests < 200:
        raise ValueError(
            "formal HTTP evidence requires at least 200 measured operations per concurrency"
        )
    output.mkdir(parents=True, exist_ok=False)
    with console(args.root, output / "server") as (address, pid):
        measurements = [
            benchmark(address, recipe, count=args.requests, concurrency=n, warmup=args.warmup)
            for n in [1, 4]
        ]
    passed = all(
        not m["failed_operations"] and all(v["p95_s"] <= 2 for v in m["per_operation"].values())
        for m in measurements
    )
    raw = {
        "recipe": recipe,
        "seed": 42,
        "server_pid": pid,
        "timing": "whole HTTP operation including JSON decoding/identity validation; sample-pages comprises two requests",
        "cache": "per-run index checked before server startup; warmup; OS page cache not flushed",
        "measurements": measurements,
        "passed": passed,
    }
    write_json(output / "http.raw.json", raw)
    result = json.dumps(
        {
            **{k: v for k, v in raw.items() if k != "measurements"},
            "measurements": [
                {k: v for k, v in m.items() if k != "observations"} for m in measurements
            ],
        },
        ensure_ascii=False,
    )
    run = execution(
        commit,
        started,
        limitations="Synthetic records, warm cache and local loopback; no training quality or real user study conclusion.",
        env=environment(data=json.dumps(recipe)),
    )
    save_evidence(
        output / "http.evidence.json", "performance", ["NFR-P01"], result, run, passed=passed
    )
    print(result, flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
