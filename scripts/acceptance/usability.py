"""Summarize anonymized human observations; templates and pilots never pass acceptance."""

import argparse
import json
import math
import re
from pathlib import Path

from nano_verl.lifecycle_io import write_json

QUESTIONS = (
    "reward_correct",
    "advantage_correct",
    "ranks_correct",
    "mask_correct",
    "sampling_version_correct",
)


def summarize(study):
    if not isinstance(study, dict) or study.get("schema_version") != 1:
        raise ValueError("study schema_version must be 1")
    if study.get("source_kind") not in {"human-observation", "pilot"}:
        raise ValueError("only declared human observations or a separate pilot can be summarized")
    if not re.fullmatch(r"[a-f0-9]{40}", study.get("tested_commit", "")):
        raise ValueError("tested_commit must identify the software participants used")
    if not isinstance(study.get("facilitator"), str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9-]*", study["facilitator"]
    ):
        raise ValueError("use the facilitator GitHub handle")
    participants = study.get("participants")
    if not isinstance(participants, list):
        raise ValueError("participants must be a list")
    seen = set()
    outcomes = []
    for person in participants:
        if not isinstance(person, dict):
            raise ValueError("participant must be an object")
        identifier = person.get("participant_id", "")
        if not re.fullmatch(r"P[0-9]{2,3}", identifier) or identifier in seen:
            raise ValueError("participant_id must be a unique anonymous P-number")
        seen.add(identifier)
        if type(person.get("non_developer")) is not bool:
            raise ValueError("non_developer must be boolean")
        if study["source_kind"] == "human-observation" and not person["non_developer"]:
            raise ValueError(
                "developer practice belongs in a separate pilot, not the target-user cohort"
            )
        for field in ("first_step_seconds", "explanation_seconds"):
            value = person.get(field)
            if value is not None and (
                type(value) not in (int, float) or not math.isfinite(value) or value < 0
            ):
                raise ValueError(f"{identifier}.{field} must be finite, nonnegative or null")
        for question in (*QUESTIONS, "start_assisted", "explanation_assisted"):
            if type(person.get(question)) is not bool:
                raise ValueError(f"{identifier}.{question} must be boolean")
        first = person.get("first_step_seconds")
        explanation = person.get("explanation_seconds")
        start_ok = first is not None and first <= 600 and not person["start_assisted"]
        explain_ok = (
            explanation is not None
            and explanation <= 900
            and all(person[q] for q in QUESTIONS)
            and not person["explanation_assisted"]
        )
        if not start_ok or not explain_ok:
            if (
                not isinstance(person.get("failure_note"), str)
                or not person["failure_note"].strip()
            ):
                raise ValueError(
                    f"{identifier}: retain a reason for every failed or unfinished task"
                )
        case = person.get("sample_case")
        if not isinstance(case, dict) or any(
            not isinstance(case.get(k), str) or not case[k].strip()
            for k in ["run_id", "attempt_id", "group_id", "sample_id", "snapshot_id"]
        ):
            raise ValueError(f"{identifier}: sample_case must identify an actual saved sample")
        if type(case.get("step_num")) is not int or case["step_num"] < 1:
            raise ValueError("sample_case step_num must be positive")
        outcomes.append(
            {
                "participant_id": identifier,
                "first_step_passed": start_ok,
                "explanation_passed": explain_ok,
                "first_step_seconds": first,
                "explanation_seconds": explanation,
                "failure_note": person.get("failure_note", ""),
            }
        )
    count = len(outcomes)
    first_count = sum(p["first_step_passed"] for p in outcomes)
    explain_count = sum(p["explanation_passed"] for p in outcomes)
    enough = count >= 10 and study["source_kind"] == "human-observation"
    passed = enough and first_count / count >= 0.9 and explain_count == count
    return {
        "schema_version": 1,
        "source_kind": study["source_kind"],
        "tested_commit": study["tested_commit"],
        "participants": count,
        "first_step_successes": first_count,
        "first_step_success_rate": first_count / count if count else None,
        "explanation_successes": explain_count,
        "status": "passed" if passed else "failed" if enough else "pending",
        "reason": "Rules evaluated from facilitator-supplied observations; authenticity requires the signed collection record."
        if enough
        else "Awaiting >=10 non-developer human observations; templates and pilots do not satisfy acceptance.",
        "outcomes": outcomes,
    }


def template(commit):
    return {
        "schema_version": 1,
        "source_kind": "human-observation",
        "tested_commit": commit,
        "facilitator": "Palind-Rome",
        "participants": [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("template")
    create.add_argument("--commit", required=True)
    create.add_argument("--output", required=True)
    report = sub.add_parser("summarize")
    report.add_argument("study")
    report.add_argument("--output", required=True)
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        raise FileExistsError("keep the original study/report; choose a new output path")
    if args.command == "template":
        value = template(args.commit)
        summarize(value)
    else:
        value = summarize(json.loads(Path(args.study).read_text()))
    write_json(path, value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
