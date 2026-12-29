#!/usr/bin/env bash
set -euo pipefail

# Manage the InfiniGPU Host Daemon (pure-Demantoid; manual start/stop/status — never autostarts on boot)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
HOST_BIN="${INFINIGPU_HOST_BIN:-$ROOT_DIR/dm/infinigpu-host/target/infinigpu-host}"
PID_FILE="/tmp/infinigpu-host.pid"
LOG_FILE="/tmp/infinigpu-host.log"

find_dm_bin() {
  if [[ -n "${DM_BIN:-}" && -x "${DM_BIN}" ]]; then
    echo "$DM_BIN"; return 0
  fi
  if command -v dm >/dev/null 2>&1; then
    command -v dm; return 0
  fi
  for cand in \
    "${ROOT_DIR}/../../Demantoid/target/release/dm" \
    "${ROOT_DIR}/../.build-tools/demantoid/target/release/dm"; do
    if [[ -x "$cand" ]]; then
      echo "$cand"; return 0
    fi
  done
  return 1
}

case "${1:-status}" in
  start)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "infinigpu-host is already running (PID $(cat "$PID_FILE"))"
      exit 0
    fi
    if [[ ! -x "$HOST_BIN" ]]; then
      DM_COMPILER="$(find_dm_bin)" || {
        echo "ERROR: Demantoid compiler 'dm' not found. Run './scripts/build-from-source.sh' or set DM_BIN." >&2
        exit 1
      }
      echo "Building verified pure-Demantoid infinigpu-host (-O3)..."
      mkdir -p "$(dirname "$HOST_BIN")"
      (cd "$ROOT_DIR/dm/infinigpu-host" \
        && "$DM_COMPILER" verify --check-lock specs.lock src/main.dm \
        && "$DM_COMPILER" build --verified -O3 -o "$HOST_BIN" src/main.dm)
    fi
    # Load TOKENKEY from parent .env if present
    if [[ -f "$ROOT_DIR/../.env" ]]; then
      TOKENKEY_VAL="$(grep -E '^TOKENKEY=' "$ROOT_DIR/../.env" | head -n1 | cut -d= -f2- || true)"
      if [[ -n "$TOKENKEY_VAL" && -z "${INFINIGPU_SECRET:-}" ]]; then
        export INFINIGPU_SECRET="$TOKENKEY_VAL"
      fi
    fi
    rm -f "$LOG_FILE"
    nohup "$HOST_BIN" >"$LOG_FILE" 2>&1 &
    echo $! > "$PID_FILE"
    sleep 1
    if kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "infinigpu-host started (PID $(cat "$PID_FILE")), binary :9443, telemetry :9444"
    else
      echo "Failed to start infinigpu-host. See $LOG_FILE" >&2
      cat "$LOG_FILE" >&2
      exit 1
    fi
    ;;
  stop)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      kill "$(cat "$PID_FILE")"
      rm -f "$PID_FILE"
      echo "infinigpu-host stopped."
    else
      rm -f "$PID_FILE"
      echo "infinigpu-host is not running."
    fi
    ;;
  status)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "infinigpu-host running (PID $(cat "$PID_FILE"))"
      curl -sf http://127.0.0.1:9444/health && echo ""
    else
      echo "infinigpu-host is stopped."
    fi
    ;;
  *)
    echo "Usage: $0 {start|stop|status}" >&2
    exit 1
    ;;
esac
