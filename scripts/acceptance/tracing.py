"""Paired real CPU runs: diagnostic tracing cost, capture and numerical identity."""

import argparse
import json
import os
import statistics
import threading
import time
from pathlib import Path

import torch

from nano_verl.application import Application
from nano_verl.checkpoint_store import CheckpointStore
from nano_verl.lifecycle_io import write_json
from nano_verl.record_store import RecordStore
from nano_verl.supervisor import ProcessIdentity
from scripts.acceptance.support import (
    environment,
    execution,
    instant,
    save_evidence,
    source_revision,
)


class MemorySampler:
    """Observed sum of RSS for verified identities, including shared-page double counting."""

    def __init__(self, path, attempt):
        self.path = Path(path) / "attempts" / attempt / "supervisor.json"
        self.stop = threading.Event()
        self.samples = 0
        self.peak = 0
        self.errors = []
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.wait(0.05):
            try:
                if not self.path.exists():
                    continue
                registry = json.loads(self.path.read_text())
                identities = [
                    registry["controller"],
                    *([registry["watcher"]] if registry.get("watcher") else []),
                    *[p["identity"] for p in registry["processes"].values()],
                ]
                seen = set()
                total = 0
                for item in identities:
                    identity = ProcessIdentity(**item)
                    if identity.pid in seen or identity.status() != "running":
                        continue
                    seen.add(identity.pid)
                    try:
                        rss = int(
                            Path(f"/proc/{identity.pid}/statm").read_text().split()[1]
                        ) * os.sysconf("SC_PAGE_SIZE")
                    except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
                        if identity.status() != "running":
                            continue
                        raise
                    if identity.status() == "running":
                        total += rss
                self.samples += 1
                self.peak = max(self.peak, total)
            except Exception as error:
                if len(self.errors) < 8:
                    self.errors.append(f"{type(error).__name__}: {error}")
                return  # A failed observer cannot silently report a valid peak.

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=3)


def numerical_state(path):
    manifest = CheckpointStore(path).latest()
    return [
        {
            kind: torch.load(
                Path(manifest["directory"]) / f"rank_{rank:04d}" / (kind + ".pt"),
                map_location="cpu",
                weights_only=True,
            )
            for kind in ["model", "optimizer", "rng"]
        }
        for rank in range(manifest["world_size"])
    ]


def same_tree(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(same_tree(v, right[k]) for k, v in left.items())
        )
    if isinstance(left, (list, tuple)):
        return (
            type(left) is type(right)
            and len(left) == len(right)
            and all(same_tree(a, b) for a, b in zip(left, right, strict=True))
        )
    return left == right


def one_run(app, name, seed, enabled, steps, *, require_update=True):
    config = {
        "model": {"kind": "tiny", "hidden_size": 8},
        "world_size": 2,
        "device": "cpu",
        "seed": seed,
        "steps": steps,
        "prompts_per_step": 4,
        "group_size": 4,
        "max_new_tokens": 1,
        "reward_rule": "numeric_format",
        "checkpoint_every": steps,
        "detailed_tracing": enabled,
        "event_limit": 100000,
    }
    started = time.perf_counter()
    launch = app.start(config, run_id=name)
    try:
        with MemorySampler(app.path(name), launch["attempt_id"]) as memory:
            final = app.wait(name, timeout=240)
        if final["state"] != "completed" or final["cleanup_status"] != "succeeded":
            raise RuntimeError(str(final))
    except BaseException:
        supervisor = app._supervisor(app.path(name), launch["attempt_id"])
        if supervisor and supervisor.read()["state"] != "finished":
            supervisor.finish("failed", "tracing acceptance aborted")
            supervisor.wait(40)
        raise
    elapsed = time.perf_counter() - started
    records = RecordStore(app.path(name))
    metrics = records.query("metrics", limit=1000)["records"]
    traces = records.query("samples", limit=1000)["records"]
    expected = steps * config["prompts_per_step"] * config["group_size"]
    if len(metrics) != steps or len(traces) != expected:
        raise AssertionError("mandatory records are missing")
    if any(r.get("record_status") != "complete" or r.get("missing_fields") for r in traces):
        raise AssertionError("incomplete mandatory trace")
    stage_count = sum(
        p.get("kind") == "event" and p.get("event") in {"stage_enter", "stage_exit", "fail"}
        for p in records.iter_snapshot()
    )
    if bool(stage_count) != enabled:
        raise AssertionError("diagnostic tracing switch not respected")
    dropped = final.get("dropped_events", 0) + sum(final.get("worker_dropped_events", []))
    if dropped or memory.errors or not memory.samples:
        raise AssertionError("capture or memory observation failed")
    observation = {
        "run_id": name,
        "attempt_id": launch["attempt_id"],
        "seed": seed,
        "enabled": enabled,
        "steps": steps,
        "attempt_wall_seconds": elapsed,
        "mean_reported_step_seconds": statistics.mean(m["step_seconds"] for m in metrics),
        "observed_peak_aggregate_rss_bytes": memory.peak,
        "memory_samples": memory.samples,
        "diagnostic_events": stage_count,
        "dropped_events": dropped,
        "mandatory_samples": len(traces),
        "nonzero_gradient_steps": sum(m["grad_norm"] > 0 for m in metrics),
        "cleanup_status": final["cleanup_status"],
    }
    metadata = CheckpointStore(app.path(name)).latest()["metadata"]
    observation["fingerprints"] = {
        k: metadata[k]
        for k in ["code_hash", "model_hash", "tokenizer_hash", "data_hash", "config_hash"]
    }
    if require_update and not any(m["grad_norm"] > 0 for m in metrics):
        raise AssertionError("no nonzero gradient observed; insufficient update comparison")
    numbers = [
        {k: v for k, v in r.items() if k not in {"run_id", "attempt_id", "committed_seq"}}
        for r in traces
    ]
    return observation, numbers, numerical_state(app.path(name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 71])
    args = parser.parse_args()
    if not 1 <= args.steps <= 50 or len(set(args.seeds)) < 3:
        raise ValueError("use >=3 distinct seeds and 1..50 steps")
    commit = source_revision()
    started = instant()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    app = Application(output / "runs")
    pairs = []
    all_runs = []
    # Warm the client imports and one private Ray startup; exclude from paired statistics.
    warmup, _, _ = one_run(app, "warmup", args.seeds[0], False, 1, require_update=False)
    for index, seed in enumerate(args.seeds):
        found = {}
        for enabled in [False, True] if index % 2 == 0 else [True, False]:
            value, traces, state = one_run(
                app, f"seed-{seed}-" + ("on" if enabled else "off"), seed, enabled, args.steps
            )
            found[enabled] = (value, traces, state)
            all_runs.append(value)
            print(json.dumps(value), flush=True)
        equal = found[True][1] == found[False][1] and same_tree(found[True][2], found[False][2])
        if not equal:
            raise AssertionError("tracing changed sampled tokens or model/optimizer/RNG state")
        on, off = found[True][0], found[False][0]
        pairs.append(
            {
                "seed": seed,
                "identical_numeric_trajectory": equal,
                "reported_step_time_ratio_on_over_off": on["mean_reported_step_seconds"]
                / off["mean_reported_step_seconds"],
                "attempt_wall_time_ratio_on_over_off": on["attempt_wall_seconds"]
                / off["attempt_wall_seconds"],
                "peak_rss_difference_bytes": on["observed_peak_aggregate_rss_bytes"]
                - off["observed_peak_aggregate_rss_bytes"],
            }
        )
    raw = {
        "warmup": warmup,
        "runs": all_runs,
        "pairs": pairs,
        "memory_method": "sum of registered verified process RSS, sampled every 50 ms; shared pages double counted; observed peaks only",
        "step_timing": "existing metric step_seconds excludes record commit/checkpoint/cleanup; attempt_wall_seconds includes startup and cleanup",
        "limits": "small CPU workload, 3 paired seeds; descriptive overhead, no significance or GPU performance claim",
    }
    write_json(output / "tracing.raw.json", raw)
    run = execution(
        commit,
        started,
        limitations=raw["limits"] + "; " + raw["memory_method"],
        env=environment(
            model="Built-in Tiny GRU hidden=8, FP32, two CPU Gloo ranks",
            data="Built-in arithmetic; numeric_format reward; paired seeds",
        ),
    )
    save_evidence(
        output / "tracing.evidence.json",
        "performance",
        ["NFR-P02"],
        json.dumps(raw, ensure_ascii=False),
        run,
        passed=True,
    )
    print(json.dumps({"pairs": pairs, "status": "passed"}), flush=True)


if __name__ == "__main__":
    main()
