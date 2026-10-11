# Agent instructions for nano-verl

## Scope and workflow

- Read `README.md` and `CONTRIBUTING.md` before changing this repository.
- Create every task branch from `dev`. Prefer `python3 scripts/branch.py start <type>/<name>`. For parallel worktrees explicitly use `git worktree add -b <type>/<name> <path> dev` after updating dev.
- Topic branches merge **only into dev**. Only same-repository `dev` may merge into `main`. Do not directly commit to or push either long-lived branch after bootstrap.
- Update a topic by rebasing onto dev; do not merge other branches into it. Never branch off another topic branch to start a new task.
- Use separate worktrees for parallel agents; agree on file ownership and preserve changes made by others. Do not reset, force-update or delete others' branches.
- Report branch protection based on an actual remote check. Hooks and CI files alone do not activate server protection or prove a branch's historical creation origin.

## Implementation

- Keep the control plane, data protocol, worker execution and algorithm math distinct. Ray manages actors/tasks; PyTorch handles model computation and collective synchronization.
- Preserve batch order, sample identities, padding masks and policy version information across split/dispatch/collect.
- Do not weaken validation or fake training outputs to make a demo pass. Distinguish a synthetic smoke example from a pretrained LLM experiment and from performance evidence.
- Use clear types and small modules. When changing behavior, add focused tests for invariants and failure modes, not tests that merely mirror implementation.
- Record architecture tradeoffs and compatibility changes in the relevant docs. Do not claim performance or model-quality improvements without measurements.

## Tools and execution limits

- Use the repository's uv environment and lockfile; do not alter other people's Conda environments. Use CPU dependencies for ordinary CI.
- The user has explicitly prohibited experiments on `NJU-A100`. Do not SSH to it. Do not run training experiments or download model weights unless a later user request explicitly authorizes that work.
- Network/model downloads are not required for ordinary governance, configuration or HTTP tests. Keep training integration opt-in.
- Run static checks appropriate to authorized changes: `uv run --no-sync ruff check .` and `uv run --no-sync ruff format --check .`. Run tests when within the requested scope; state only results actually obtained.
- Never commit weights, large datasets, checkpoints, generated run outputs, secrets or personal machine credentials. Avoid adding remote execution to hooks or default CI.
- Use trusted official references for technical facts; for papers prefer arXiv HTML when available. Define symbols before using formulas in explanations.

## Delivery

- Commit coherent changes with conventional commit messages. Review the diff before staging explicitly selected files.
- Provide what changed, why, and relevant checks. Preserve unresolved issues rather than hiding them or describing plans as completed work.
- Do not publish packages or launch remote jobs as a side effect of a code edit. The manual release workflow prepares a draft GitHub release from main.
