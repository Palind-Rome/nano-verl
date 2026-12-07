"""Run real Chromium against an owned HTTP server; no API fixtures or fake training."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from nano_verl.application import Application
from nano_verl.supervisor import ProcessIdentity
from scripts.acceptance.performance import inspect_fixture
from scripts.acceptance.support import (
    ROOT,
    console,
    environment,
    execution,
    instant,
    save_evidence,
    source_revision,
)


def cleanup_owned_root(root):
    app = Application(root)
    problems = []
    for run in app.list_runs():
        if run.get("cleanup_status") == "succeeded" and run.get("state") in {
            "completed",
            "stopped",
            "failed",
        }:
            continue
        path = app.path(run["run_id"])
        attempt = run["attempt_id"]
        supervisor = app._supervisor(path, attempt)
        if supervisor:
            if supervisor.read()["state"] != "finished":
                supervisor.finish("failed", "acceptance browser exited before normal stop")
                supervisor.wait(40)
            if supervisor.read()["cleanup_status"] != "succeeded":
                problems.append(run["run_id"])
        else:
            launch = json.loads((path / "attempts" / attempt / "launch.json").read_text())
            if launch.get("controller"):
                identity = ProcessIdentity(**launch["controller"])
                if identity.status() == "running":
                    identity.send_signal(signal.SIGTERM)
                    end = time.monotonic() + 5
                    while identity.status() == "running" and time.monotonic() < end:
                        time.sleep(0.05)
                    if identity.status() == "running":
                        identity.send_signal(signal.SIGKILL)
                        end = time.monotonic() + 5
                        while identity.status() == "running" and time.monotonic() < end:
                            time.sleep(0.05)
                if identity.status() != "exited":
                    problems.append(run["run_id"] + ":controller")
            # Resources can only start after a Supervisor exists; recheck after
            # the identity-bound child has stopped in case startup raced us.
            supervisor = app._supervisor(path, attempt)
            if supervisor and supervisor.read()["state"] != "finished":
                supervisor.finish("failed", "acceptance launch cleanup")
                supervisor.wait(40)
            if supervisor and supervisor.read()["cleanup_status"] != "succeeded":
                problems.append(run["run_id"])
    if problems:
        raise RuntimeError("Unconfirmed acceptance resources: " + ", ".join(problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["performance", "reconnect"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    commit = source_revision()
    started = instant()
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    if root == output or root in output.parents:
        raise ValueError("keep reports outside the Run fixture root")
    if args.mode == "performance":
        recipe = inspect_fixture(root)
        if recipe["runs"] != 100 or recipe["steps_per_run"] != 1000:
            raise ValueError("requires 100x1000 synthetic scale")
    elif root.exists() and any(root.iterdir()):
        raise ValueError("reconnect acceptance requires an empty dedicated Run root")
    output.mkdir(parents=True, exist_ok=False)
    code = 1
    failure = None
    try:
        with (
            console(root, output / "server") as (address, _),
            (output / "browser.log").open("x") as log,
        ):
            env = {
                **os.environ,
                "NANO_CONSOLE_URL": address,
                "NANO_OUTPUT": str(output),
                "NANO_ACCEPTANCE_MODE": args.mode,
                "NANO_RUNS_ROOT": str(root),
                "NANO_PYTHON": sys.executable,
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
            }
            result = subprocess.run(
                [args.node, str(ROOT / "scripts/check_interface_acceptance.cjs")],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=log,
                timeout=300,
            )
            code = result.returncode
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
    finally:
        if args.mode == "reconnect":
            try:
                cleanup_owned_root(root)
            except Exception as error:
                code = 1
                failure = f"cleanup: {error}"
    raw = (
        json.loads((output / "browser.raw.json").read_text())
        if (output / "browser.raw.json").exists()
        else {}
    )
    if failure:
        raw["failure"] = failure
    kind = "performance" if args.mode == "performance" else "cpu-integration"
    criteria = ["NFR-P01"] if args.mode == "performance" else ["F07", "AC16", "AC17"]
    run = execution(
        commit,
        started,
        run_id=raw.get("run_id"),
        attempt_id=raw.get("attempt_id"),
        limitations="Real Chromium and local loopback; automated operation, not a target-user study.",
        env=environment(
            model="No model: synthetic scale"
            if args.mode == "performance"
            else "Tiny GRU hidden=8, two CPU Gloo ranks",
            data="Synthetic 100x1000 fixture"
            if args.mode == "performance"
            else "Built-in arithmetic",
        ),
    )
    run["environment"]["dependencies"] += (
        f"; playwright={raw.get('playwright_version', 'unreported')}; chromium={raw.get('browser_version', 'unreported')}; node={raw.get('node_version', 'unreported')}"
    )
    if args.mode == "reconnect":
        run["fault_timing"] = {
            key: raw.get(key)
            for key in [
                "observer",
                "clock",
                "t_fault",
                "t_detect",
                "t_terminate",
                "t_clean",
                "unobserved_reason",
            ]
        }
        if not raw.get("observer"):
            run["fault_timing"].update(
                observer=f"Python orchestrator pid={os.getpid()}",
                clock="monotonic_ns",
                unobserved_reason="Browser command failed before reporting fault observations.",
            )
    passed = code == 0 and failure is None
    save_evidence(
        output / "browser.evidence.json",
        kind,
        criteria,
        json.dumps(raw, ensure_ascii=False),
        run,
        passed=passed,
    )
    print(
        json.dumps(
            {"mode": args.mode, "passed": passed, "output": str(output), "failure": failure}
        ),
        flush=True,
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
