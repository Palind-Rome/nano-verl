#!/usr/bin/env python3
"""Validate repository configuration and relative documentation links."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

import yaml

ROOT = Path(__file__).resolve().parents[1]


class UniqueLoader(yaml.BaseLoader):
    pass


def mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError(f"Duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)


def main() -> None:
    files = (
        subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )
    files = sorted({x for x in files if x and (ROOT / x).is_file()})
    known = {x["name"] for x in json.loads((ROOT / ".github/labels.json").read_text())}
    assert len(known) == len(json.loads((ROOT / ".github/labels.json").read_text()))
    for name in files:
        path = ROOT / name
        if name.endswith(".json"):
            json.loads(path.read_text())
        if name.endswith((".yaml", ".yml")):
            value = yaml.load(path.read_text(), Loader=UniqueLoader)
            if name.startswith(".github/ISSUE_TEMPLATE/") and path.name != "config.yml":
                assert value.get("name") and value.get("description") and value.get("body"), name
                assert all(x in known for x in value.get("labels", [])), name
                ids = [x["id"] for x in value["body"] if "id" in x]
                assert len(ids) == len(set(ids)), name
            if name.startswith(".github/workflows/"):
                assert "pull_request_target" not in value["on"], name
                assert "permissions" in value, name
                for job in value["jobs"].values():
                    if "uses" not in job:
                        assert job.get("timeout-minutes"), name
                    for step in job.get("steps", []):
                        if "uses" in step and not step["uses"].startswith("./"):
                            assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", step["uses"]), (
                                name,
                                step["uses"],
                            )
        if name.endswith(".md"):
            content = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
            for target in re.findall(r"\]\(([^\s)]+)\)", content):
                if target.startswith(("https:", "http:", "mailto:", "#")):
                    continue
                destination = unquote(target.split("#", 1)[0])
                assert (path.parent / destination).exists(), (name, target)
    print(f"Repository configuration and documentation: {len(files)} files checked")


if __name__ == "__main__":
    main()
