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
    # PyPI に出す sdist と wheel に、benchmarks や docs の画像などが紛れ込んでいないか確かめる
    extra="$(
      { tar tzf "$dist"/*.tar.gz | sed 's|^[^/]*/||'; unzip -Z1 "$dist"/*.whl; } |
        grep -Ev '^$|^(src/)?saddletag(/|$)|^src/?$|^saddletag-[^/]*\.dist-info/|^(PKG-INFO|pyproject\.toml|pyproject\.toml\.orig|README\.md|LICENSE|NOTICE)$' || true
    )"
    if [ -n "$extra" ]; then
      echo "unexpected files in sdist/wheel:" >&2
      echo "$extra" >&2
      exit 1
    fi
    # PyPI は sdist に pax 形式を求める。GNU 形式の見出しや、許されない種類の項目がないか確かめる
    uv run --locked python - "$dist"/*.tar.gz <<'PY'
import gzip
import sys

raw = gzip.open(sys.argv[1]).read()
pos = n = 0
while raw[pos:pos + 512].strip(b"\0"):
    head = raw[pos:pos + 512]
    magic, kind = head[257:265], head[156:157]
    # 0: ファイル、5: ディレクトリ、x・g: pax の追加の見出し
    if magic != b"ustar\x0000" or kind not in (b"0", b"5", b"x", b"g"):
        sys.exit(f"sdist is not in pax format: magic {magic!r}, type {kind!r} at byte {pos}")
    size = int(head[124:136].strip(b"\0 ") or b"0", 8)
    pos += 512 + (size + 511) // 512 * 512
    n += 1
if not n:
    sys.exit("sdist is empty")
PY
    uv run --isolated --no-project --with "$(ls "$dist"/*.whl)" saddletag
  )
}

case "${1:-all}" in
  test) run_test ;;
  lint) run_lint ;;
  all) run_test; run_lint ;;
  *) echo "usage: $0 [test|lint]" >&2; exit 2 ;;
esac
