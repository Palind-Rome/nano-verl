"""Explicit two-device rehearsal and numerical acceptance. Never selects GPU by default."""

import argparse
import json
import math
from pathlib import Path

import ray
import torch

from nano_verl.application import Application
from nano_verl.config import TrainConfig
from nano_verl.record_store import RecordStore
from nano_verl.workers import TrainingWorker
from scripts.acceptance.fixed_batch import _config, _fixed_batch
from scripts.acceptance.support import (
    environment,
    execution,
    instant,
    save_evidence,
    source_revision,
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


class Probe(TrainingWorker):
    """Inspect the real update in isolated test actors without changing production RPCs."""

    def measure(self, seed, empty):
        torch.manual_seed(seed)
        config = TrainConfig.from_dict({**self.config.to_dict(), "seed": seed})
        batch, initial = _fixed_batch(config)
        self.module.load_state_dict(initial)
        self.optimizer.state.clear()
        if empty:
            batch["response_mask"][:2] = False
        total = int(batch["response_mask"].sum())
        rows = slice(2 * self.rank, 2 * self.rank + 2) if config.world_size == 2 else slice(None)
        result = self._update({k: v[rows] for k, v in batch.items()}, total)
        snap = {"grad": {}, "param": {}, "adam": {}}
        for name, p in self.module.named_parameters():
            snap["grad"][name] = p.grad.detach().cpu()
            snap["param"][name] = p.detach().cpu()
            for key, value in self.optimizer.state[p].items():
                snap["adam"][name + "/" + key] = value.detach().cpu()
        return result, snap


CASES = [(seed, empty) for seed in (17, 42) for empty in (False, True)]


def measure(world, device):
    cfg = {**_config(world).to_dict(), "device": device}
    remote = ray.remote(
        num_cpus=1, num_gpus=int(device == "cuda"), max_restarts=0, max_task_retries=0
    )(Probe)
    actors = []
    try:
        for rank in range(world):
            actors.append(remote.remote(rank, cfg))
        addr = ray.get(actors[0].endpoint.remote(), timeout=120)
        infos = ray.get([a.initialize.remote(*addr) for a in actors], timeout=150)
        check_workers(infos, device, world)
        return [ray.get([a.measure.remote(*case) for a in actors], timeout=90) for case in CASES]
    finally:
        for actor in actors:
            ray.kill(actor, no_restart=True)


def check_workers(infos, device, world):
    require(sorted(i["rank"] for i in infos) == list(range(world)), "missing rank")
    for i in infos:
        require(
            i["ddp"]
            and i["device"] == device
            and i["backend"] == ("nccl" if device == "cuda" else "gloo"),
            "wrong backend",
        )
    if device == "cuda":
        ids = {i["gpu_uuid"] for i in infos}
        require(
            len(ids) == world and not ids.intersection({None, "", "None"}), "distinct GPUs required"
        )


def compare(one, two):
    rows = []
    for (seed, empty), [(ref, state)], pair in zip(CASES, one, two, strict=True):
        tokens = [r["tokens"] for r, _ in pair]
        require(
            len(pair) == 2
            and sum(tokens) == ref["tokens"]
            and (tokens[0] == 0) == empty
            and tokens[0] != tokens[1],
            "bad mask",
        )
        require(ref["grad_norm"] > 0, "zero gradient")
        loss = sum(r["loss"] for r, _ in pair) / 2
        errors = {"loss": abs(loss - ref["loss"])}
        passed = math.isfinite(loss) and errors["loss"] <= 1e-5 + 1e-4 * abs(ref["loss"])
        for _, actual in pair:
            for kind, values in state.items():
                require(values and values.keys() == actual[kind].keys(), "state mismatch")
                for name, target in values.items():
                    value = actual[kind][name]
                    require(
                        target.shape == value.shape and target.dtype == value.dtype,
                        "tensor mismatch",
                    )
                    delta = (value - target).abs()
                    errors[kind] = max(errors.get(kind, 0), delta.max().item())
                    passed &= bool(
                        (
                            torch.isfinite(value)
                            & torch.isfinite(target)
                            & (delta <= 1e-5 + 1e-4 * target.abs())
                        ).all()
                    )
        rows.append(dict(seed=seed, tokens=tokens, maximum_absolute_error=errors, passed=passed))
    return rows


def commits(path, attempt):
    result = []
    for file in sorted((path / "record-log").glob("*.jsonl")):
        for line in file.read_text().splitlines():
            p = json.loads(line)["payload"]
            if p["kind"] != "step_committed":
                continue
            e = p["evidence"]
            t = e["token"]
            step = len(result) + 1
            require(
                t["attempt_id"] == attempt
                and t["run_id"] == path.name
                and t["step_num"] == p["step_num"] == e["committed_version"] == step
                and t["policy_version"] == step - 1,
                "wrong version",
            )
            acks = e["acknowledgements"]
            require(
                sorted(a["rank"] for a in acks) == [0, 1]
                and all(
                    a["success"] and a["token"] == t and a["candidate_version"] == step
                    for a in acks
                ),
                "invalid ack",
            )
            result.append(e)
    require(len(result) == 10, "expected ten commits")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = instant()
    commit = source_revision()
    out = args.output.resolve()
    out.mkdir(parents=True)
    gpu = args.device == "cuda"
    if gpu:
        require(
            torch.cuda.device_count() == 2 and torch.distributed.is_nccl_available(),
            "expose exactly two CUDA GPUs with NCCL",
        )
    run = "dual-" + args.device
    path = out / "runs" / run
    cfg = {
        "model": {"kind": "tiny", "hidden_size": 32},
        "world_size": 2,
        "device": args.device,
        "steps": 10,
        "prompts_per_step": 4,
        "group_size": 8,
        "max_new_tokens": 1,
        "checkpoint_every": 5,
        "reward_rule": "numeric_format",
        "seed": 42,
    }
    app = Application(path.parent)
    app.start(cfg, run_id=run)
    status = app.wait(run, 600)
    require(status["state"] == "completed" and status["cleanup_status"] == "succeeded", str(status))
    infos = status["workers"]
    check_workers(infos, args.device, 2)
    records = RecordStore(path)
    metrics = records.query("metrics")["records"]
    require(len(metrics) == 10 and any(m["grad_norm"] > 0 for m in metrics), "no active update")
    for step in range(1, 11):
        samples = records.query("samples", step_num=step)["records"]
        require(
            len(samples) == 32 and all(s["sampling_version"] == step - 1 for s in samples),
            "bad sampling version",
        )
    raw = dict(
        config=cfg,
        workers=infos,
        metrics=metrics,
        commits=commits(path, status["attempt_id"]),
        cleanup=status["cleanup_status"],
    )

    def save():
        (out / "raw.json").write_text(json.dumps(raw, indent=2, allow_nan=False))

    save()
    ray.init(
        address="local", num_cpus=2, include_dashboard=False, object_store_memory=128 * 1024 * 1024
    )
    try:
        rows = compare(measure(1, args.device), measure(2, args.device))
    finally:
        ray.shutdown()
    raw["comparisons"] = rows
    save()
    meta = json.loads((path / "run.json").read_text())["initial_metadata"]
    env = environment(
        model="Tiny GRU " + meta["model_hash"], data="Arithmetic " + meta["data_hash"]
    )
    if gpu:
        env["hardware"] += "; " + ", ".join(torch.cuda.get_device_name(i) for i in range(2))
        env["dependencies"] += f"; CUDA {torch.version.cuda}, NCCL {torch.cuda.nccl.version()}"
    passed = all(r["passed"] for r in rows)
    report = execution(
        commit,
        started,
        run_id=run,
        attempt_id=status["attempt_id"],
        env=env,
        limitations="Tiny FP32 only. Fixed batch uses hidden size 8 and seeds 17,42. "
        + ("Single node NCCL." if gpu else "CPU rehearsal only; no GPU acceptance."),
    )
    save_evidence(
        out / "evidence.json",
        "gpu" if gpu else "cpu-integration",
        ["AC03", "AC04"] if gpu else ["AC04"],
        "10 commits. Elementwise atol=1e-5, rtol=1e-4. " + json.dumps(rows),
        report,
        passed=passed,
    )
    require(passed, "numerical tolerance exceeded")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
