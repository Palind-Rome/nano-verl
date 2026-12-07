"""Validate versioned acceptance evidence."""

import json
from datetime import datetime
from importlib.resources import files

from jsonschema import Draft202012Validator

SCHEMA = json.loads(files(__package__).joinpath("evidence.schema.json").read_text(encoding="utf-8"))
VALIDATOR = Draft202012Validator(SCHEMA)


def validate_evidence(record: object) -> None:
    """Raise ValueError with the offending field when a record is invalid."""
    for error in VALIDATOR.iter_errors(record):
        raise ValueError(f"{error.json_path}: {error.message}")

    if "execution" not in record:
        return
    execution = record["execution"]
    instants = {}
    for name in ("started_at", "finished_at"):
        try:
            instants[name] = datetime.fromisoformat(execution[name])
        except ValueError as exc:
            raise ValueError(f"execution.{name}: invalid timestamp") from exc
    if instants["finished_at"] < instants["started_at"]:
        raise ValueError("execution.finished_at precedes started_at")

    if timing := execution.get("fault_timing"):
        previous = None
        for name in ("t_fault", "t_detect", "t_terminate", "t_clean"):
            reading = timing[name]
            if reading is None:
                continue
            if previous is not None and reading < previous:
                raise ValueError(f"execution.fault_timing.{name} precedes an earlier observation")
            previous = reading
