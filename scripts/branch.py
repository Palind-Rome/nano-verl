#!/usr/bin/env python3
"""Create a topic branch from a clean, current dev branch."""

from __future__ import annotations

import argparse
import subprocess
import sys

from check_branch_policy import PolicyError, git, is_ancestor, topic_branch


def start(name: str, *, offline: bool = False) -> str:
    if not topic_branch(name):
        raise PolicyError("Choose a topic such as feat/worker-group or fix/batch-order.")
    subprocess.run(["git", "check-ref-format", "--branch", name], check=True, capture_output=True)
    if git("status", "--porcelain"):
        raise PolicyError("Working tree is not clean; commit or stash changes first.")
    if git("branch", "--list", name):
        raise PolicyError(f"Branch {name} already exists.")
    has_origin = "origin" in git("remote").splitlines()
    if has_origin and not offline:
        git("fetch", "--prune", "origin", "+refs/heads/dev:refs/remotes/origin/dev")
    if not git("branch", "--list", "dev"):
        if not has_origin:
            raise PolicyError("No dev branch exists; repository bootstrap is incomplete.")
        git("branch", "--track", "dev", "origin/dev")
    git("switch", "dev")
    if has_origin:
        if not is_ancestor("dev", "origin/dev"):
            raise PolicyError(
                "Local dev is ahead or diverged. Do not discard it; resolve with a maintainer."
            )
        git("merge", "--ff-only", "origin/dev")
    baseline = git("rev-parse", "dev")
    git("switch", "--create", name, "dev")
    # Local audit metadata, deliberately not a tracked file in every branch.
    # It is useful for inspection but is editable and is not proof of origin.
    git("config", f"branch.{name}.nanoVerlBase", baseline)
    return baseline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("start", help="fetch dev and start a topic branch from it")
    create.add_argument("name")
    create.add_argument(
        "--offline", action="store_true", help="use cached origin/dev without fetching"
    )
    args = parser.parse_args()
    try:
        baseline = start(args.name, offline=args.offline)
    except (PolicyError, subprocess.CalledProcessError) as exc:
        print(f"Cannot create branch: {exc}", file=sys.stderr)
        return 1
    print(f"Created {args.name} from dev ({baseline[:12]}). Open its PR against dev.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
