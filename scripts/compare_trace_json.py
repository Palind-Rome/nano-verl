#!/usr/bin/env python3
"""Compare one browser sample with the CLI page for the same snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web", required=True, help="web sample JSON from check_trace_live.cjs")
    parser.add_argument("--cli", required=True, help="CLI trace --json output")
    parser.add_argument("--output", required=True, help="combined evidence path")
    args = parser.parse_args()

    web = json.loads(Path(args.web).read_text(encoding="utf-8"))
    cli = json.loads(Path(args.cli).read_text(encoding="utf-8"))
    if web["snapshot_id"] != cli["snapshot_id"]:
        raise SystemExit("snapshot differs between browser and CLI")
    record = web["record"]
    matches = [
        item
        for item in cli["records"]
        if all(
            item.get(name) == record.get(name)
            for name in ["run_id", "attempt_id", "step_num", "group_id", "sample_id"]
        )
    ]
    if len(matches) != 1 or matches[0] != record:
        raise SystemExit("CLI record differs from the browser sample")
    digest = hashlib.sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    result = {
        "evidence_kind": "same-sample-cli-web",
        "snapshot_id": web["snapshot_id"],
        "sample": {
            "run_id": record["run_id"],
            "attempt_id": record["attempt_id"],
            "step_num": record["step_num"],
            "group_id": record["group_id"],
            "sample_id": record["sample_id"],
        },
        "record_sha256": digest,
        "cli_equal": True,
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
