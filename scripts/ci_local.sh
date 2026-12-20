#!/usr/bin/env bash
# 手元で CI 相当を回す。.github/workflows/ci.yml の matrix と同じ Python で scripts/ci.sh を呼ぶ。
set -euo pipefail
cd "$(dirname "$0")/.."

TEST_VERSIONS=(3.12 3.13 3.14)
LINT_VERSION=3.12
summary=()
fail=0

run() {  # run <label> <version> <mode>
  local label="$1" ver="$2" mode="$3"
  echo "=== $label (Python $ver) ==="
  if UV_PYTHON="$ver" UV_PROJECT_ENVIRONMENT=".venv-ci-$ver" scripts/ci.sh "$mode"; then
    summary+=("PASS  $label  Python $ver")
  else
    summary+=("FAIL  $label  Python $ver")
    fail=1
  fi
}

for v in "${TEST_VERSIONS[@]}"; do run test "$v" test; done
run lint "$LINT_VERSION" lint

echo
echo "=== 結果 ==="
printf '%s\n' "${summary[@]}"
exit "$fail"
