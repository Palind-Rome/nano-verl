#!/usr/bin/env python3
"""Best-effort local guards and CI checks for the dev-first workflow.

Git stores commits, not the historical branch-creation command. These checks
verify routes and ancestry; protected branches and review provide enforcement.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

TOPIC = re.compile(
    r"(?:feat|fix|chore|docs|test|refactor|perf|build|ci|dependabot)/[a-z0-9][a-z0-9._/-]*\Z"
)
PROTECTED = {"main", "dev"}


class PolicyError(RuntimeError):
    """A requested Git action violates the project workflow."""


def git(*args: str, check: bool = True) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if check and result.returncode:
        raise PolicyError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout.strip()


def topic_branch(name: str) -> bool:
    return bool(TOPIC.fullmatch(name)) and ".." not in name and not name.endswith("/")


def current_branch() -> str:
    name = git("symbolic-ref", "--quiet", "--short", "HEAD", check=False)
    if not name:
        raise PolicyError("Detached HEAD: switch to a topic branch created from dev.")
    return name


def check_route(base: str, head: str, *, same_repository: bool = True) -> None:
    if not same_repository:
        raise PolicyError("Use a branch in this private repository, not a fork.")
    if base == "main" and head == "dev":
        return
    if base == "dev" and topic_branch(head):
        return
    raise PolicyError(f"Forbidden route {head} -> {base}; use topic -> dev -> main.")


def is_ancestor(ancestor: str, descendant: str) -> bool:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise PolicyError(result.stderr.strip() or "Cannot inspect ancestry.")
    return result.returncode == 0


def check_pull_request(event: dict) -> None:
    pr = event["pull_request"]
    base, head = pr["base"], pr["head"]
    base_repo = (base.get("repo") or {}).get("full_name")
    head_repo = (head.get("repo") or {}).get("full_name")
    same_repository = bool(base_repo and base_repo == head_repo)
    check_route(base["ref"], head["ref"], same_repository=same_repository)
    if base["ref"] == "dev":
        if not is_ancestor(base["sha"], head["sha"]):
            raise PolicyError(
                "Topic branch must contain the current dev baseline. "
                "Rebase onto origin/dev, rerun checks, and update the PR."
            )
    else:
        # main uses merge commits; its previous release commit need not itself
        # appear on dev. The previous dev tip must remain in dev's ancestry.
        parents = git("rev-list", "--parents", "-n", "1", base["sha"]).split()[1:]
        baseline = parents[1] if len(parents) == 2 else base["sha"]
        if len(parents) > 2 or not is_ancestor(baseline, head["sha"]):
            raise PolicyError("dev must contain the previously released dev history.")


def check_merge() -> None:
    target = current_branch()
    merge_path = Path(git("rev-parse", "--git-path", "MERGE_HEAD"))
    if not merge_path.exists():
        raise PolicyError("No merge is in progress.")
    sources = merge_path.read_text().splitlines()
    if len(sources) != 1:
        raise PolicyError("Only a two-parent merge is allowed.")
    names = git(
        "for-each-ref",
        "--format=%(refname)",
        "--points-at",
        sources[0],
        "refs/heads/",
        "refs/remotes/origin/",
    ).splitlines()
    names = [
        name.removeprefix("refs/heads/").removeprefix("refs/remotes/origin/") for name in names
    ]
    if target == "main" and "dev" in names:
        return
    if target == "dev" and any(topic_branch(name) for name in names):
        return
    raise PolicyError(
        f"Cannot verify permitted merge into {target}. "
        "Only topic -> dev and dev -> main are allowed. Rebase topic branches to update them."
    )


def check_commit() -> None:
    branch = current_branch()
    merge_path = Path(git("rev-parse", "--git-path", "MERGE_HEAD"))
    if merge_path.exists():
        check_merge()
    elif branch in PROTECTED:
        raise PolicyError(f"Direct commits on {branch} are forbidden. Create a topic from dev.")
    elif not topic_branch(branch):
        raise PolicyError("Use feat/, fix/, chore/, docs/, test/, refactor/, perf/, build/ or ci/.")


def check_push(lines: str) -> None:
    # Check the destination ref, not the currently checked-out branch. This also
    # catches `git push origin topic:main`, deletions and multi-ref pushes.
    for line in lines.splitlines():
        fields = line.split()
        if len(fields) != 4:
            raise PolicyError("Invalid pre-push input.")
        _, _, destination, _ = fields
        if destination in {"refs/heads/main", "refs/heads/dev"}:
            raise PolicyError(
                f"Direct push to {destination} is forbidden. Push the topic and merge a GitHub PR."
            )
        if destination.startswith("refs/heads/") and not topic_branch(
            destination.removeprefix("refs/heads/")
        ):
            raise PolicyError(f"Unsupported branch name: {destination}.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["commit", "merge", "push", "pr"])
    parser.add_argument("--event", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "commit":
            check_commit()
        elif args.mode == "merge":
            check_merge()
        elif args.mode == "push":
            check_push(sys.stdin.read())
        else:
            path = args.event or Path(os.environ["GITHUB_EVENT_PATH"])
            check_pull_request(json.loads(path.read_text()))
    except (PolicyError, KeyError, OSError, ValueError) as exc:
        print(f"Branch policy: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
