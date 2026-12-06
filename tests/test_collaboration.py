"""Pure metadata policy regressions; no network or substituted production APIs."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ci_scope import needs_tests
from collaboration import check_message, dependencies, issue_number, validate_issue, validate_pr


@pytest.fixture
def issue():
    return {
        "number": 7,
        "state": "open",
        "assignees": [{"login": "Palind-Rome"}],
        "labels": [
            {"name": x}
            for x in ["type:task", "area:automation", "priority:p1", "status:ready", "agent:ready"]
        ],
        "body": "## 目标\n明确目标\n## 实现范围\n单任务\n## 验收条件\n- [ ] 可验证结果\n## 依赖\n<!-- depends-on: none -->\n## 评审\n@onnisama",
    }


@pytest.fixture
def pr(issue):
    return {
        "title": "ci: validate task ownership",
        "body": "Closes #7\n\n## Agent 记录\nactual checks",
        "base": {"ref": "dev", "repo": {"full_name": "Palind-Rome/nano-verl"}},
        "head": {"ref": "ci/7-policy", "repo": {"full_name": "Palind-Rome/nano-verl"}},
        "assignees": copy.deepcopy(issue["assignees"]),
        "labels": [{"name": x} for x in ["type:task", "area:automation", "agent:assisted"]],
    }


def test_ready_task_and_dev_pr(issue, pr):
    validate_issue(issue, agent=True)
    validate_pr(pr, issue)


def test_completed_acceptance_checkboxes_do_not_block_review(issue, pr):
    issue["body"] = issue["body"].replace("- [ ]", "- [x]")
    validate_pr(pr, issue)


@pytest.mark.parametrize(
    "message", ["fix: preserve history", "feat(storage)!: new manifest", "ci: 验证任务依赖"]
)
def test_conventional_messages(message):
    check_message(message)


@pytest.mark.parametrize(
    "message", ["misc changes", "fix: ", "feat: a" + "x" * 100, "ci: bypass [skip ci]"]
)
def test_bad_messages_rejected(message):
    with pytest.raises(ValueError):
        check_message(message)


def test_closing_issue_works_for_non_default_branch():
    assert issue_number("## 关联任务\nCloses #42\n\n正文") == 42
    assert issue_number("```\nCloses #9\n```\nCloses #42") == 42


@pytest.mark.parametrize(
    "body",
    [
        "Closes #1\nCloses #2",
        "Fixes #1",
        "Closes owner/repo#1",
        "<!-- Closes #1 -->",
        "```\nCloses #1\n```",
    ],
)
def test_ambiguous_or_cross_repository_task_rejected(body):
    with pytest.raises(ValueError):
        issue_number(body)


def test_dependency_metadata():
    assert dependencies("<!-- depends-on: #3, #2 -->") == [2, 3]
    assert dependencies("<!-- depends-on: none -->") == []
    with pytest.raises(ValueError):
        dependencies("<!-- depends-on: execute shell -->")


@pytest.mark.parametrize(
    "change",
    [
        "no-owner",
        "unknown-owner",
        "blocked",
        "two-types",
        "not-agent-ready",
        "missing-acceptance",
        "self-dependency",
        "pull-request",
    ],
)
def test_unready_task_rejected(issue, change):
    if change == "no-owner":
        issue["assignees"] = []
    elif change == "unknown-owner":
        issue["assignees"] = [{"login": "not-a-member"}]
    elif change == "blocked":
        issue["labels"] = [
            {"name": "status:blocked"} if x["name"] == "status:ready" else x
            for x in issue["labels"]
        ]
    elif change == "two-types":
        issue["labels"].append({"name": "type:bug"})
    elif change == "not-agent-ready":
        issue["labels"] = [x for x in issue["labels"] if x["name"] != "agent:ready"]
    elif change == "missing-acceptance":
        issue["body"] = issue["body"].replace("- [ ]", "- done")
    elif change == "self-dependency":
        issue["body"] = issue["body"].replace("depends-on: none", "depends-on: #7")
    else:
        issue["pull_request"] = {"url": "PR"}
    with pytest.raises(ValueError):
        validate_issue(issue, agent=True)


@pytest.mark.parametrize(
    "change", ["wrong-owner", "wrong-area", "no-record", "wrong-issue", "topic-to-main", "fork"]
)
def test_pr_must_match_task(issue, pr, change):
    if change == "wrong-owner":
        pr["assignees"] = [{"login": "onnisama"}]
    elif change == "wrong-area":
        pr["labels"][1] = {"name": "area:core"}
    elif change == "no-record":
        pr["body"] = "Closes #7"
    elif change == "wrong-issue":
        pr["body"] = pr["body"].replace("#7", "#8")
    elif change == "topic-to-main":
        pr["base"]["ref"] = "main"
    else:
        pr["head"]["repo"]["full_name"] = "someone/fork"
    with pytest.raises((ValueError, RuntimeError)):
        validate_pr(pr, issue)


def test_release_uses_same_task_policy(issue, pr):
    pr["head"]["ref"], pr["base"]["ref"] = "dev", "main"
    validate_pr(pr, issue)


def test_only_documentation_can_skip_behavior_tests():
    assert not needs_tests(["README.md", "docs/testing.md"])
    assert needs_tests([])
    for path in [
        "src/nano_verl/storage.py",
        "unknown/new.conf",
        ".github/workflows/ci.yml",
        "uv.lock",
        "scripts/collaboration.py",
    ]:
        assert needs_tests(["README.md", path])


def test_task_completion_requires_current_review_and_merged_ci(pr):
    from collaboration import validate_completion

    pr.update(merged=True, merge_commit_sha="merged", user={"login": "Palind-Rome"})
    pr["head"]["sha"] = "head"
    reviews = [{"user": {"login": "onnisama"}, "state": "APPROVED", "commit_id": "head"}]
    checks = [
        {
            "id": i,
            "name": name,
            "head_sha": "merged",
            "status": "completed",
            "conclusion": "success",
        }
        for i, name in enumerate(
            [
                "Branch policy",
                "Quality (Python 3.11)",
                "Quality (Python 3.12)",
                "Build package",
                "CI",
            ]
        )
    ]
    validate_completion(pr, [], checks)
    validate_completion(pr, reviews, checks, required_approvals=1)
    for changed_reviews in [
        [],
        [{"user": {"login": "Palind-Rome"}, "state": "APPROVED", "commit_id": "head"}],
        [{"user": {"login": "onnisama"}, "state": "APPROVED", "commit_id": "old"}],
        reviews
        + [{"user": {"login": "onnisama"}, "state": "CHANGES_REQUESTED", "commit_id": "head"}],
    ]:
        with pytest.raises(ValueError):
            validate_completion(pr, changed_reviews, checks, required_approvals=1)
    for changed_checks in [
        [],
        checks[:-1],
        checks + [{**checks[-1], "id": 99, "conclusion": "failure"}],
    ]:
        with pytest.raises(ValueError):
            validate_completion(pr, reviews, changed_checks)
    pr["merged"] = False
    with pytest.raises(ValueError):
        validate_completion(pr, reviews, checks)
