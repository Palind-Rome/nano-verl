.PHONY: setup lint format test integration build serve
setup:
	uv sync --locked --extra cpu --group dev
	bash scripts/install_hooks.sh
lint:
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .
format:
	uv run --no-sync ruff check --fix .
	uv run --no-sync ruff format .
test:
	uv run --no-sync pytest -m 'not integration'
integration:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync pytest -m integration
build:
	uv build
serve:
	uv run --no-sync nano-verl serve
