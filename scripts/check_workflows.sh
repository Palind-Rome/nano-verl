#!/bin/sh
# Pinned official actionlint binary for the CI's Linux x86_64 environment.
set -eu
cd "$(git rev-parse --show-toplevel)"
if [ -n "${ACTIONLINT_BIN:-}" ]; then
  exec "$ACTIONLINT_BIN" -color
fi
test "$(uname -s):$(uname -m)" = Linux:x86_64 || {
  echo 'Set ACTIONLINT_BIN to an installed actionlint 1.7.12 on this platform.' >&2
  exit 1
}
tool_dir=.local/tools/actionlint-1.7.12
mkdir -p "$tool_dir"
archive="$tool_dir/actionlint.tar.gz"
if [ ! -f "$archive" ]; then
  curl --fail --location --silent --show-error --retry 2 --connect-timeout 15 --max-time 120 \
    https://github.com/rhysd/actionlint/releases/download/v1.7.12/actionlint_1.7.12_linux_amd64.tar.gz \
    -o "$archive.tmp"
  mv "$archive.tmp" "$archive"
fi
printf '%s  %s\n' 8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8 "$archive" | sha256sum --check
tar -xzf "$archive" -C "$tool_dir" actionlint
exec "$tool_dir/actionlint" -color
