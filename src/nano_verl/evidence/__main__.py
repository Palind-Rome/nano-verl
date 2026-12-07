"""Validate acceptance evidence and report each recorded status."""

import argparse
import json
import sys
from pathlib import Path

from nano_verl.evidence import validate_evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="+", help="one evidence record per JSON file")
    args = parser.parse_args()
    invalid = False
    for path in args.records:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            validate_evidence(record)
        except (OSError, ValueError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            invalid = True
        else:
            print(f"{path}: {record['evidence_kind']} {record['status']}")
    return int(invalid)


if __name__ == "__main__":
    sys.exit(main())
