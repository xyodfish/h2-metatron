#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="/home/xiayu/miniconda3/envs/AMP_mjlab/bin/python"
RUN_NAME="h2_metatron_p5_wm4_seed42"
RUN_DIR="$ROOT/runs/$RUN_NAME"
LOG_DIR="$ROOT/logs"
LOG_FILE="$LOG_DIR/p5_formal.log"
UNIT="h2-metatron-p5.service"

mkdir -p "$LOG_DIR"

is_running() {
  systemctl --user is-active --quiet "$UNIT"
}

worker() {
  cd "$ROOT"
  attempts=0
  while true; do
    resume=()
    if [[ -f "$RUN_DIR/run_contract.json" ]]; then
      resume=(--resume)
    fi

    set +e
    PYTHONPATH="$ROOT/src" "$PYTHON" -m h2_metatron.p5_train \
      --run-name "$RUN_NAME" \
      --target-updates 12820 \
      --num-envs 1024 \
      --rollout-steps 32 \
      --minibatch-size 1024 \
      --mini-epochs 2 \
      --imagined-steps 4 \
      --save-interval 500 \
      --seed 42 \
      "${resume[@]}"
    exit_code=$?
    set -e
    if [[ $exit_code -eq 0 ]]; then
      exit 0
    fi

    attempts=$((attempts + 1))
    if [[ $attempts -ge 3 ]]; then
      echo "P5 failed three times; preserving the latest atomic checkpoint." >&2
      exit "$exit_code"
    fi

    sleep 10
  done
}

case "${1:-status}" in
  start)
    if is_running; then
      echo "already running: $UNIT"
      exit 0
    fi

    systemctl --user reset-failed "$UNIT" 2>/dev/null || true
    systemd-run --user \
      --unit="${UNIT%.service}" \
      --property="WorkingDirectory=$ROOT" \
      --property="StandardOutput=append:$LOG_FILE" \
      --property="StandardError=append:$LOG_FILE" \
      "$0" worker
    echo "started: unit=$UNIT log=$LOG_FILE"
    ;;
  worker)
    worker
    ;;
  status)
    systemctl --user status "$UNIT" --no-pager || true
    if [[ -f "$RUN_DIR/status.json" ]]; then
      sed -n '1,200p' "$RUN_DIR/status.json"
    fi
    ;;
  logs)
    tail -n 160 "$LOG_FILE"
    ;;
  stop)
    if is_running; then
      systemctl --user stop "$UNIT"
      echo "stopped: $UNIT"
    fi
    ;;
  *)
    echo "usage: $0 {start|status|logs|stop}" >&2
    exit 2
    ;;
esac
