#!/bin/sh
set -eu
cd "$(git rev-parse --show-toplevel)"
chmod +x .githooks/pre-commit .githooks/pre-merge-commit .githooks/pre-push .githooks/commit-msg
git config --local core.hooksPath .githooks
printf '%s\n' 'Installed branch, commit-message, merge and push guards. Run uv sync --locked --extra cpu --group dev before committing.'
