"""Git governance regression tests; never import or run the training runtime."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location(
    "check_branch_policy", SCRIPTS / "check_branch_policy.py"
)
assert spec and spec.loader
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Do not inherit developer hooks/signing settings in disposable test repos.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)
    git(tmp_path, "init", "--initial-branch=main")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "commit", "--allow-empty", "-m", "bootstrap")
    git(tmp_path, "branch", "dev")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("head", ["feat/worker-group", "fix/order", "chore/deps", "docs/adr"])
def test_topics_target_dev_only(head: str) -> None:
    policy.check_route("dev", head)
    with pytest.raises(policy.PolicyError):
        policy.check_route("main", head)
    with pytest.raises(policy.PolicyError):
        policy.check_route("feat/other", head)


def test_main_only_accepts_same_repository_dev() -> None:
    policy.check_route("main", "dev")
    with pytest.raises(policy.PolicyError):
        policy.check_route("main", "dev", same_repository=False)
    with pytest.raises(policy.PolicyError):
        policy.check_route("dev", "main")


@pytest.mark.parametrize("name", ["main", "dev", "--evil", "feat/", "feat/a..b", "feature"])
def test_invalid_topic_name(name: str) -> None:
    assert not policy.topic_branch(name)


def test_direct_commits_protected_but_topic_allowed(repo: Path) -> None:
    for name in ("main", "dev"):
        git(repo, "switch", name)
        with pytest.raises(policy.PolicyError, match="Direct commits"):
            policy.check_commit()
    git(repo, "switch", "-c", "feat/example", "dev")
    policy.check_commit()


def test_detached_head_rejected(repo: Path) -> None:
    git(repo, "switch", "--detach")
    with pytest.raises(policy.PolicyError, match="Detached"):
        policy.check_commit()


@pytest.mark.parametrize("destination", ["refs/heads/main", "refs/heads/dev"])
def test_push_checks_destination_including_deletion(destination: str) -> None:
    sha = "a" * 40
    with pytest.raises(policy.PolicyError):
        policy.check_push(f"refs/heads/feat/x {sha} {destination} {sha}\n")
    with pytest.raises(policy.PolicyError):
        policy.check_push(f"(delete) {'0' * 40} {destination} {sha}\n")


def test_topic_push_allowed() -> None:
    policy.check_push(f"refs/heads/feat/x {'a' * 40} refs/heads/feat/x {'0' * 40}\n")


def make_pr(base: str, head: str, base_sha: str, head_sha: str) -> dict:
    return {
        "pull_request": {
            "base": {"ref": base, "sha": base_sha, "repo": {"full_name": "test/nano-verl"}},
            "head": {"ref": head, "sha": head_sha, "repo": {"full_name": "test/nano-verl"}},
        }
    }


def test_stale_dev_baseline_requires_rebase(repo: Path) -> None:
    git(repo, "switch", "-c", "feat/work", "dev")
    git(repo, "commit", "--allow-empty", "-m", "work")
    head = git(repo, "rev-parse", "HEAD")
    base = git(repo, "rev-parse", "dev")
    policy.check_pull_request(make_pr("dev", "feat/work", base, head))
    git(repo, "switch", "dev")
    git(repo, "commit", "--allow-empty", "-m", "dev moves")
    base = git(repo, "rev-parse", "HEAD")
    with pytest.raises(policy.PolicyError, match="current dev baseline"):
        policy.check_pull_request(make_pr("dev", "feat/work", base, head))


def test_second_release_accepts_dev_without_main_merge_commit(repo: Path) -> None:
    git(repo, "switch", "dev")
    git(repo, "commit", "--allow-empty", "-m", "first integrated change")
    git(repo, "switch", "main")
    git(repo, "merge", "--no-ff", "dev", "-m", "release one")
    released = git(repo, "rev-parse", "main")
    git(repo, "switch", "dev")
    git(repo, "commit", "--allow-empty", "-m", "next integrated change")
    head = git(repo, "rev-parse", "dev")
    assert not policy.is_ancestor(released, head)
    policy.check_pull_request(make_pr("main", "dev", released, head))


def test_local_merge_checks_source_ref(repo: Path) -> None:
    git(repo, "switch", "-c", "feat/work", "dev")
    git(repo, "commit", "--allow-empty", "-m", "work")
    git(repo, "switch", "dev")
    git(repo, "merge", "--no-ff", "--no-commit", "feat/work")
    policy.check_merge()
    policy.check_commit()
    git(repo, "merge", "--abort")
    git(repo, "switch", "main")
    git(repo, "merge", "--no-ff", "--no-commit", "feat/work")
    with pytest.raises(policy.PolicyError, match="Cannot verify"):
        policy.check_merge()


def test_branch_helper_starts_at_dev_not_current_topic(repo: Path) -> None:
    git(repo, "switch", "-c", "feat/old", "dev")
    git(repo, "commit", "--allow-empty", "-m", "old work")
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "branch.py"), "start", "fix/new", "--offline"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert git(repo, "branch", "--show-current") == "fix/new"
    assert git(repo, "rev-parse", "HEAD") == git(repo, "rev-parse", "dev")
    assert git(repo, "config", "branch.fix/new.nanoVerlBase") == git(repo, "rev-parse", "dev")


def test_branch_helper_refuses_dirty_tree(repo: Path) -> None:
    (repo / "uncommitted.txt").write_text("keep this")
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "branch.py"), "start", "feat/new", "--offline"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "not clean" in result.stderr
    assert (repo / "uncommitted.txt").read_text() == "keep this"
