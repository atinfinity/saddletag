#!/usr/bin/env bash
# macOS の CI が、実行マシンを割り当てられずに取り消されたときだけ、時間をおいて再実行する（#275）。
# .github/workflows/macos-retry.yml が呼ぶ。gh と、GH_TOKEN（actions: write）が要る。
# 使い方:
#   scripts/macos_retry.sh check <run_id> <attempt>   読むだけ。割り当て不足なら shortage、ほかは other を出す
#   scripts/macos_retry.sh run <run_id>               1 回目の実行を判定し、待って再実行する
# 環境変数: MAX_RETRIES（既定 2）、WAIT_SECONDS（既定 3600）、DRY_RUN=1（再実行の代わりに 1 行出して終わる）
set -euo pipefail

REPO="${GITHUB_REPOSITORY:-atinfinity/saddletag}"
MAX_RETRIES="${MAX_RETRIES:-2}"
WAIT_SECONDS="${WAIT_SECONDS:-3600}"
POLL_SECONDS=60
POLL_LIMIT=60   # 割り当て待ち 約 15 分 + テストの上限 30 分に、余裕を足した回数

# 割り当て不足では、run は failure、ジョブは cancelled になり、実行マシンもステップもない。
# 人が取り消すと run が cancelled になり、テストの失敗や時間切れでは実行マシンとステップが残る。
# $(...) の中には set -e が効かないので、API の失敗は return 1 で呼び出し元に伝える。
classify() {
  local run_id=$1 attempt=$2 conclusion unassigned
  conclusion="$(gh api "repos/$REPO/actions/runs/$run_id/attempts/$attempt" --jq .conclusion)" || return 1
  unassigned="$(gh api "repos/$REPO/actions/runs/$run_id/attempts/$attempt/jobs" --jq \
    '(.jobs | length > 0) and all(.jobs[]; .conclusion == "cancelled" and (.runner_id // 0) == 0 and (.steps | length) == 0)')" || return 1
  if [ "$conclusion" = failure ] && [ "$unassigned" = true ]; then
    echo shortage
  else
    echo other
  fi
}

# 再実行した attempt が終わるまで待つ。途中の API の失敗は、次の回で読み直す
wait_completed() {
  local run_id=$1 attempt=$2 i status
  for ((i = 0; i < POLL_LIMIT; i++)); do
    sleep "$POLL_SECONDS"
    status="$(gh api "repos/$REPO/actions/runs/$run_id/attempts/$attempt" --jq .status)" || status=unknown
    if [ "$status" = completed ]; then return 0; fi
  done
  echo "attempt $attempt が $((POLL_LIMIT * POLL_SECONDS / 60)) 分たっても終わりません" >&2
  return 1
}

run() {
  local run_id=$1 attempt kind current latest
  for ((attempt = 1; ; attempt++)); do
    kind="$(classify "$run_id" "$attempt")"
    echo "attempt $attempt: $kind"
    if [ "$kind" != shortage ]; then return 0; fi
    if ((attempt > MAX_RETRIES)); then
      echo "$MAX_RETRIES 回再実行しても割り当てがないので、終わります"
      return 0
    fi

    echo "$WAIT_SECONDS 秒待ちます"
    sleep "$WAIT_SECONDS"

    current="$(gh api "repos/$REPO/actions/runs/$run_id" --jq .run_attempt)"
    if [ "$current" != "$attempt" ]; then
      echo "人が先に再実行した（いまは attempt ${current}）ので、何もしません"
      return 0
    fi
    latest="$(gh api "repos/$REPO/actions/workflows/macos.yml/runs?per_page=1" --jq '.workflow_runs[0].id')"
    if [ "$latest" != "$run_id" ]; then
      echo "新しい実行（${latest}）があるので、何もしません"
      return 0
    fi

    if [ "${DRY_RUN:-}" = 1 ]; then
      echo "DRY_RUN: $run_id を再実行するところです"
      return 0
    fi
    echo "再実行します"
    gh run rerun "$run_id" -R "$REPO"
    wait_completed "$run_id" "$((attempt + 1))"
  done
}

case "${1:-}:$#" in
  check:3) classify "$2" "$3" ;;
  run:2) run "$2" ;;
  *) echo "usage: $0 check <run_id> <attempt> | run <run_id>" >&2; exit 2 ;;
esac
