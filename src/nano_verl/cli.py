"""CLI adapter for the shared local Application service."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from nano_verl.application import Application
from nano_verl.config import TrainConfig
from nano_verl.query import export_run

__all__ = ["main", "export_run"]


def parser():
    root = argparse.ArgumentParser(prog="nano-verl")
    commands = root.add_subparsers(dest="command", required=True)
    validate = commands.add_parser(
        "validate", help="scan all inputs and local hardware without training"
    )
    validate.add_argument("--config", required=True)
    train = commands.add_parser("train", help="launch a supervised Attempt and return its identity")
    train.add_argument("--config", required=True)
    train.add_argument("--output", default="runs")
    train.add_argument("--run-id")
    train.add_argument("--wait", action="store_true")
    resume = commands.add_parser(
        "resume", help="inspect recovery; --confirm TOKEN explicitly accepts the displayed plan"
    )
    resume.add_argument("--run-dir", required=True)
    resume.add_argument("--steps", type=int, required=True, help="target total steps")
    resume.add_argument("--checkpoint")
    resume.add_argument("--max-minutes", type=float)
    resume.add_argument("--confirm", metavar="TOKEN")
    resume.add_argument("--wait", action="store_true")
    for name in ["status", "stop", "checkpoints"]:
        commands.add_parser(name).add_argument("--run-dir", required=True)
    trace = commands.add_parser("trace", help="query the same snapshot and fields as Web")
    trace.add_argument("--run-dir")
    trace.add_argument("--archive", help="read one fixed export ZIP without a Run")
    trace.add_argument(
        "--kind",
        choices=["samples", "metrics", "events", "attempts", "checkpoints"],
        default="samples",
    )
    trace.add_argument("--attempt", default="current")
    trace.add_argument("--step", type=int)
    trace.add_argument("--group")
    trace.add_argument("--sample")
    trace.add_argument("--request", help="filter stage events by request_id")
    trace.add_argument("--limit", type=int, default=100)
    trace.add_argument("--cursor")
    trace.add_argument("--snapshot")
    trace.add_argument("--json", action="store_true")
    trace.add_argument(
        "--include-uncommitted",
        action="store_true",
        help="inspect failed or pending capture with --attempt ID or all",
    )
    derive = commands.add_parser(
        "derive", help="write a new configuration draft without changing or launching the baseline"
    )
    derive.add_argument("--run-dir", required=True)
    derive.add_argument(
        "--changes", required=True, help="JSON object of changed configuration fields"
    )
    derive.add_argument("--description", required=True)
    derive.add_argument("--destination", required=True)
    export = commands.add_parser(
        "export", help="export one immutable snapshot, excluding weights and runtime secrets"
    )
    export.add_argument("--run-dir", required=True)
    export.add_argument("--destination", required=True)
    export.add_argument("--snapshot")
    serve = commands.add_parser("serve", help="open the local training console")
    serve.add_argument("--root", default="runs")
    serve.add_argument("--port", type=int, default=8765)
    return root


def main(argv=None):
    os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
    args = parser().parse_args(argv)
    try:
        if args.command == "serve":
            import uvicorn

            from nano_verl.web import create_app

            if not 1024 <= args.port <= 65535:
                raise ValueError("port must be between 1024 and 65535")
            uvicorn.run(create_app(Path(args.root)), host="127.0.0.1", port=args.port)
            return 0
        if args.command == "trace" and args.archive:
            if args.run_dir:
                raise ValueError("trace accepts exactly one of --run-dir or --archive")
            from nano_verl.query import ArchiveQuery

            result = ArchiveQuery(args.archive).page(
                args.kind,
                attempt=args.attempt,
                step_num=args.step,
                group_id=args.group,
                sample_id=args.sample,
                request_id=args.request,
                snapshot_id=args.snapshot,
                limit=args.limit,
                cursor=args.cursor,
                include_uncommitted=args.include_uncommitted,
            )
            if not args.json:
                print(
                    f"Snapshot {result['snapshot_id']} · {result['validity']} · {len(result['records'])} records"
                )
                for record in result["records"]:
                    print(json.dumps(record, ensure_ascii=False, indent=2))
                if result["missing_reason"]:
                    print("Missing:", result["missing_reason"])
                if result["next_cursor"]:
                    print("Next cursor:", result["next_cursor"])
                return 0
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
            return 0
        if args.command == "validate":
            from nano_verl.inputs import validate_inputs

            value = validate_inputs(TrainConfig.load(args.config))
            value.pop("dataset")
            result = {"valid": True, **value}
        elif args.command == "train":
            app = Application(args.output)
            raw = (
                json.loads(Path(args.config).read_text())
                if Path(args.config).suffix == ".json"
                else None
            )
            if isinstance(raw, dict) and "baseline_run_id" in raw and "config" in raw:
                result = app.start(raw["config"], run_id=args.run_id, provenance=raw)
            else:
                result = app.start(TrainConfig.load(args.config), run_id=args.run_id)
        else:
            if not args.run_dir:
                raise ValueError("trace requires --run-dir or --archive")
            path = Path(args.run_dir).expanduser().absolute()
            app = Application(path.parent)
            run = path.name
            if args.command == "resume":
                parameters = {
                    "steps": args.steps,
                    "checkpoint_id": args.checkpoint,
                    "max_minutes": args.max_minutes,
                }
                result = (
                    app.resume(run, **parameters, confirmed=True, confirmation_token=args.confirm)
                    if args.confirm
                    else app.preflight_resume(run, **parameters)
                )
            elif args.command == "status":
                result = app.status(run)
            elif args.command == "stop":
                result = app.stop(run)
            elif args.command == "checkpoints":
                from nano_verl.checkpoint_store import CheckpointStore

                result = CheckpointStore(app.path(run)).catalog()
            elif args.command == "trace":
                if args.kind == "checkpoints":
                    from nano_verl.checkpoint_store import CheckpointStore

                    rows = CheckpointStore(app.path(run)).catalog()
                    result = {
                        "schema_version": 2,
                        "run_id": run,
                        "snapshot_id": None,
                        "records": rows,
                        "next_cursor": None,
                        "validity": "current",
                        "missing_reason": None if rows else "record_not_found",
                        "warnings": [],
                    }
                else:
                    result = app.query(
                        run,
                        args.kind,
                        attempt=args.attempt,
                        step_num=args.step,
                        group_id=args.group,
                        sample_id=args.sample,
                        request_id=args.request,
                        limit=args.limit,
                        cursor=args.cursor,
                        snapshot_id=args.snapshot,
                        include_uncommitted=args.include_uncommitted,
                    )
                if not args.json:
                    print(
                        f"Snapshot {result['snapshot_id']} · {result['validity']} · {len(result['records'])} records"
                    )
                    for record in result["records"]:
                        print(json.dumps(record, ensure_ascii=False, indent=2))
                    if result["missing_reason"]:
                        print("Missing:", result["missing_reason"])
                    if result["next_cursor"]:
                        print("Next cursor:", result["next_cursor"])
                    return 0
            elif args.command == "derive":
                result = app.derive(run, json.loads(args.changes), description=args.description)
                with Path(args.destination).open("x") as stream:
                    json.dump(result, stream, ensure_ascii=False, indent=2)
                result = {**result, "destination": str(Path(args.destination).resolve())}
            else:
                result = export_run(
                    app.path(run), Path(args.destination), snapshot_id=args.snapshot
                )
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        if (
            getattr(args, "wait", False)
            and isinstance(result, dict)
            and result.get("state") == "queued"
        ):
            while True:
                try:
                    final = app.wait(result["run_id"], timeout=60)
                    break
                except TimeoutError:
                    continue
            print(json.dumps(final, ensure_ascii=False, allow_nan=False), flush=True)
            return (
                0
                if final["state"] in {"completed", "stopped"}
                and final["cleanup_status"] == "succeeded"
                else 1
            )
        return 0
    except (Exception, KeyboardInterrupt) as error:
        print(
            json.dumps({"error": type(error).__name__, "message": str(error)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == "__main__":
    sys.exit(main())
