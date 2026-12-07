"""Explicit, scoped fault plans for the course acceptance cases."""

FAULTS = {
    "actor_create_failure": ("F01", "AC13", "before creating Rank 1"),
    "worker_exit": ("F02", "AC05", "before one update"),
    "phase_stall": ("F02", "AC05", "inside one Worker update while heartbeat stays healthy"),
    "stale_ack": ("F03", "BR02/BR06", "after update, before all-rank confirmation"),
    "partial_save": ("F04", "AC14", "after Rank 0 state, before Rank 1"),
    "disk_full": ("F04", "AC14", "after rank files, before manifest publication"),
    "controller_exit": ("F06", "AC15", "after rollout, before update"),
    "cleanup_identity_mismatch": ("F06", "AC19", "before resource cleanup"),
}


def validate_fault(plan, config):
    if plan is None:
        return None
    if (
        not isinstance(plan, dict)
        or set(plan) - {"kind", "step", "rank"}
        or plan.get("kind") not in FAULTS
    ):
        raise ValueError("fault plan must select a documented local injection point")
    result = {"kind": plan["kind"], "step": plan.get("step", 1), "rank": plan.get("rank", 0)}
    if type(result["step"]) is not int or not 1 <= result["step"] <= config.steps:
        raise ValueError("fault step must lie inside this run")
    if type(result["rank"]) is not int or not 0 <= result["rank"] < config.world_size:
        raise ValueError("fault rank must belong to this WorkerGroup")
    if result["kind"] in {"actor_create_failure", "partial_save"} and config.world_size < 2:
        raise ValueError("this fault requires at least two Workers")
    return result
