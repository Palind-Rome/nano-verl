.PHONY: setup lint format governance workflows test integration build check serve repo-sync agent-brief task-ready task-finish
ISSUE ?=
PR ?=
setup:
	uv sync --locked --extra cpu --group dev
	bash scripts/install_hooks.sh
lint:
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .
format:
	uv run --no-sync ruff check --fix .
	uv run --no-sync ruff format .
governance:
	uv run --no-sync python scripts/check_repository.py
	uv run --no-sync pytest tests/test_branch_policy.py tests/test_collaboration.py -q
workflows:
	sh scripts/check_workflows.sh
test:
	mkdir -p .local/test-results
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' uv run --no-sync pytest -m 'not integration and not gpu' --junitxml=.local/test-results/unit.xml
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' uv run --no-sync pytest tests/test_algorithms.py tests/test_data.py --junitxml=.local/test-results/numerics.xml
integration:
	mkdir -p .local/test-results
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' RAY_USAGE_STATS_ENABLED=0 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 OMP_NUM_THREADS=1 uv run --no-sync pytest -m 'integration and not gpu' --junitxml=.local/test-results/integration.xml
build:
	uv run --no-sync python -m build --no-isolation
	python3 scripts/check_package.py
check: lint governance workflows test build
serve:
	uv run --no-sync nano-verl serve
repo-sync:
	python3 scripts/collaboration.py sync
agent-brief:
	python3 scripts/collaboration.py brief $(ISSUE)
task-ready:
	python3 scripts/collaboration.py ready $(ISSUE)
task-finish:
	python3 scripts/collaboration.py finish $(PR)
