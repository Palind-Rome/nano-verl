"""Configuration-only derivation: never mutate the baseline or resume its algorithm."""

import copy

from nano_verl.config import CONTROL_FIELDS, TrainConfig


def configuration_diff(before, after, prefix=""):
    result = []
    for key in sorted(set(before) | set(after)):
        path = f"{prefix}.{key}" if prefix else key
        old, new = before.get(key), after.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            result.extend(configuration_diff(old, new, path))
        elif old != new:
            result.append({"field": path, "before": old, "after": new})
    return result


def derive_configuration(baseline, changes, *, baseline_run_id, description, code_hash):
    if not isinstance(changes, dict) or not isinstance(baseline_run_id, str) or not baseline_run_id:
        raise ValueError("changes and baseline_run_id are required")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("derivation needs a change description")
    original = TrainConfig.from_dict(baseline).to_dict()
    merged = copy.deepcopy(original)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(copy.deepcopy(value))
        else:
            merged[key] = copy.deepcopy(value)
    config = TrainConfig.from_dict(merged)
    differences = configuration_diff(original, config.to_dict())
    return {
        "schema_version": 2,
        "baseline_run_id": baseline_run_id,
        "description": description,
        "code_hash": code_hash,
        "config": config.to_dict(),
        "changes": differences,
        "multi_factor": len(differences) > 1,
    }


def resume_configuration(saved, updates):
    if not isinstance(updates, dict) or set(updates) - CONTROL_FIELDS:
        raise ValueError(
            "resume only permits runtime control changes; derive a new Run for algorithm changes"
        )
    original = TrainConfig.from_dict(saved)
    result = TrainConfig.from_dict({**original.to_dict(), **updates})
    if result.compatibility_hash() != original.compatibility_hash():
        raise ValueError("resume changed computational semantics")
    return result
