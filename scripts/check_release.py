#!/usr/bin/env python3
"""Fail before delivery unless this is a new, version-matched main release."""

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path


def main() -> None:
    tag = sys.argv[1]
    assert os.environ.get("GITHUB_REF") == "refs/heads/main", "Dispatch Release package on main"
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    assert re.fullmatch(r"v\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?", tag) and tag == "v" + version
    subprocess.run(["git", "merge-base", "--is-ancestor", "HEAD", "origin/main"], check=True)
    found = subprocess.run(["git", "show-ref", "--verify", f"refs/tags/{tag}"], capture_output=True)
    assert found.returncode == 1, "Refusing an existing tag or invalid repository state"
    print(f"Release {tag}: main commit and version validated")


if __name__ == "__main__":
    main()
