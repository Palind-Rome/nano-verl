"""One CLI for humans, UI subprocesses, and authorized development agents."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import uuid
import zipfile
from pathlib import Path

from nano_verl.config import TrainConfig
from nano_verl.storage import RUN_ID, RunStore


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="nano-verl")
    commands = root.add_subparsers(dest="command", required=True)
    validate = commands.add_parser(
        "validate", help="validate configuration without loading a model"
    )
    validate.add_argument("--config", required=True)
    train = commands.add_parser("train", help="start a synchronous Ray/DDP experiment")
    train.add_argument("--config", required=True)
    train.add_argument("--output", default="runs")
    train.add_argument("--run-id", default=None)
    resume = commands.add_parser("resume", help="resume the last committed checkpoint")
    resume.add_argument("--run-dir", required=True)
    resume.add_argument(
        "--steps", type=int, required=True, help="target total steps, not extra steps"
    )
    for name in ("stop", "status"):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", required=True)
    export = commands.add_parser("export", help="export records (model checkpoints excluded)")
    export.add_argument("--run-dir", required=True)
    export.add_argument("--destination", required=True)
    serve = commands.add_parser("serve", help="open the local four-view console")
    serve.add_argument("--root", default="runs")
    serve.add_argument("--port", type=int, default=8765)
    return root


def export_run(run_dir: Path, destination: Path) -> None:
    run_dir = run_dir.resolve()
    if not (run_dir / "config.json").is_file():
        raise ValueError("not an experiment directory")
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError("export destination already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    allowed = ["config.json", "status.json", "metrics.jsonl", "samples.jsonl", "events.jsonl"]
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in allowed:
            file = run_dir / name
            if file.is_file() and not file.is_symlink():
                archive.write(file, name)
        for manifest in sorted((run_dir / "checkpoints").glob("step_*/manifest.json")):
            if (
                re.fullmatch(r"step_\d{6,}", manifest.parent.name)
                and not manifest.is_symlink()
                and not manifest.parent.is_symlink()
            ):
                archive.write(manifest, str(manifest.relative_to(run_dir)))


def main(argv: list[str] | None = None) -> int:
    # Single-node workers use this already-synchronized project environment.
    # Ray's uv hook otherwise copies --no-sync into a package without .venv.
    os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
    args = parser().parse_args(argv)
    store = None
    try:
        if args.command == "validate":
            config = TrainConfig.load(args.config)
            if config.data_path and not Path(config.data_path).is_file():
                raise ValueError("data_path is not a file")
            print(json.dumps({"valid": True, "config": config.to_dict()}, ensure_ascii=False))
        elif args.command in {"train", "resume"}:
            from nano_verl.trainer import Trainer

            if args.command == "train":
                config = TrainConfig.load(args.config)
                run_id = args.run_id or f"run-{uuid.uuid4().hex[:12]}"
                if not RUN_ID.fullmatch(run_id):
                    raise ValueError("invalid run id")
                store = RunStore(Path(args.output) / run_id)
                existing = store.read_status()
                if existing and existing.get("state") != "queued":
                    raise ValueError("run already exists; use resume")
                Trainer(config, store).run()
            else:
                store = RunStore(args.run_dir)
                raw = json.loads((store.path / "config.json").read_text())
                config = TrainConfig.from_dict({**raw, "steps": args.steps})
                Trainer(config, store, resume=True).run()
        elif args.command == "stop":
            path = Path(args.run_dir).resolve()
            if not (path / "status.json").is_file():
                raise ValueError("run does not exist")
            (path / "stop.request").touch()
            print(json.dumps({"run_id": path.name, "stop_requested": True}))
        elif args.command == "status":
            print((Path(args.run_dir) / "status.json").read_text())
        elif args.command == "export":
            export_run(Path(args.run_dir), Path(args.destination))
            print(json.dumps({"destination": str(Path(args.destination).resolve())}))
        else:
            import uvicorn

            from nano_verl.web import create_app

            if not 1024 <= args.port <= 65535:
                raise ValueError("port must be between 1024 and 65535")
            uvicorn.run(create_app(Path(args.root)), host="127.0.0.1", port=args.port)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        # A rejected new launch must not remain queued after the CLI exits.
        # Never overwrite an already-running experiment when its lock is busy.
        if store is not None:
            record = store.read_status()
            if record.get("state") in {None, "queued"} and record.get("pid") in {None, os.getpid()}:
                store.status(
                    state="failed", phase="failed", error=f"{type(error).__name__}: {error}"
                )
        print(
            json.dumps({"error": type(error).__name__, "message": str(error)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == "__main__":
    sys.exit(main())
