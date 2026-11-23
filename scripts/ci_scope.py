#!/usr/bin/env python3
"""Only documentation-only diffs may skip the CPU behavior suite."""

import json
import os
import subprocess
from pathlib import Path


def needs_tests(paths: list[str]) -> bool:
    return not paths or any(not p.endswith(".md") for p in paths)


def main() -> None:
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    if os.environ.get("CI_FULL") == "true" or "pull_request" not in event:
        required = True
    else:
        pr = event["pull_request"]
        names = (
            subprocess.check_output(
                ["git", "diff", "--name-only", "-z", pr["base"]["sha"], pr["head"]["sha"]]
            )
            .decode()
            .split("\0")
        )
        required = needs_tests([x for x in names if x])
    value = str(required).lower()
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"tests={value}\n")
    print(f"Run CPU behavior suite: {value}; governance checks and packaging always run")


if __name__ == "__main__":
    main()
