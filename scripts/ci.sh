#!/usr/bin/env bash
# CI の本体。GitHub Actions も scripts/ci_local.sh もこれを呼ぶ。
# 使い方: scripts/ci.sh [test|lint]   (引数なしなら両方)
# Python のバージョンは環境変数 UV_PYTHON で指定する。
set -euo pipefail
cd "$(dirname "$0")/.."

run_test() {
  uv sync --locked
  uv run --locked pytest
}

run_lint() {
  uv run --locked ruff check .
  uv run --locked python -m compileall -q src tests benchmarks
  # 一時ディレクトリはサブシェルの EXIT trap で、途中失敗でも必ず消す
  (
    dist="$(mktemp -d)"
    trap 'rm -rf "$dist"' EXIT
    uv build -o "$dist"
    uv run --isolated --no-project --with "$(ls "$dist"/*.whl)" saddletag
  )
}

case "${1:-all}" in
  test) run_test ;;
  lint) run_lint ;;
  all) run_test; run_lint ;;
  *) echo "usage: $0 [test|lint]" >&2; exit 2 ;;
esac
