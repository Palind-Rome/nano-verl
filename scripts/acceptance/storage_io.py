"""Serial durable writes, indexed reads and loopback HTTP on the same synthetic samples."""

import argparse
import json
import platform
import random
import sqlite3
import tempfile
from pathlib import Path
from time import perf_counter_ns

import httpx

from nano_verl.lifecycle_io import write_json
from nano_verl.record_store import RecordStore
from scripts.acceptance.performance import fixture_rows
from scripts.acceptance.support import console, instant, percentile


def measure(root, steps, tokens, seed):
    run = "storage-test"
    store = RecordStore.create(root / run, run_id=run)
    store.begin_attempt("A0", metadata={"synthetic": True})
    times = {k: [] for k in ("prepare", "commit", "write", "index", "http")}
    for step in range(1, steps + 1):
        rows = fixture_rows(step, tokens)
        start = perf_counter_ns()
        store.prepare_step("A0", step, samples=rows, metrics={"reward_mean": 0.5})
        middle = perf_counter_ns()
        store.commit_step("A0", step, evidence={"fixture": True})
        end = perf_counter_ns()
        times["prepare"].append((middle - start) / 1e6)
        times["commit"].append((end - middle) / 1e6)
        times["write"].append((end - start) / 1e6)
    store.finish_attempt("A0", "completed")
    write_json(
        store.path / "config.json",
        {"steps": steps, "group_size": 4, "prompts_per_step": 1, "world_size": 2},
    )
    write_json(
        store.path / "status.json",
        {
            "state": "completed",
            "step": steps,
            "total_steps": steps,
            "cleanup_status": "succeeded",
            "benchmark_fixture": True,
        },
    )
    order = list(range(1, steps + 1))
    random.Random(seed).shuffle(order)
    with (
        console(root, root.parent / "service") as (address, _),
        httpx.Client(trust_env=False) as client,
    ):

        def request(step):
            return (
                client.get(address + f"/api/runs/{run}/samples", params={"step_num": step})
                .raise_for_status()
                .json()
            )

        request(1)
        store.query("samples", step_num=1)
        for step in order:
            start = perf_counter_ns()
            local = store.query("samples", step_num=step)
            middle = perf_counter_ns()
            page = request(step)
            end = perf_counter_ns()
            times["index"].append((middle - start) / 1e6)
            times["http"].append((end - middle) / 1e6)
            if local["snapshot_id"] != page["snapshot_id"] or local["records"] != page["records"]:
                raise ValueError("inconsistent read")
            expected = fixture_rows(step, tokens)
            if len(page["records"]) != 4 or any(
                r["step_num"] != step or any(r[k] != v for k, v in ref.items())
                for r, ref in zip(page["records"], expected, strict=True)
            ):
                raise ValueError(f"invalid step {step}")
    return {
        "journal_bytes": sum(p.stat().st_size for p in store.journal_paths()),
        "order": order,
        "ms": times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    if args.steps < 1 or args.output.exists():
        parser.error("use positive steps and a new output file")
    result = {
        "date": instant(),
        "steps": args.steps,
        "python": platform.python_version(),
        "kernel": platform.release(),
        "sqlite": sqlite3.sqlite_version,
        "loads": [],
    }
    for width in (64, 256):
        runs = []
        for seed in (17, 42, 71):
            with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
                runs.append(measure(Path(tmp).resolve() / "runs", args.steps, width, seed))
        summary = {}
        for k in runs[0]["ms"]:
            values = [v for r in runs for v in r["ms"][k]]
            summary[k] = [round(percentile(values, q), 3) for q in (0.5, 0.95, 0.99)]
        print(width, summary, flush=True)
        result["loads"].append({"tokens": width, "runs": runs, "p50_p95_p99_ms": summary})
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
