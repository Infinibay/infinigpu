#!/usr/bin/env bash
set -euo pipefail

# Manage the InfiniGPU Host Daemon (manual start/stop/status — never autostarts on boot)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
HOST_BIN="$ROOT_DIR/target/release/infinigpu-host"
PID_FILE="/tmp/infinigpu-host.pid"
LOG_FILE="/tmp/infinigpu-host.log"

case "${1:-status}" in
  start)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "infinigpu-host is already running (PID $(cat "$PID_FILE"))"
      exit 0
    fi
    if [[ ! -x "$HOST_BIN" ]]; then
      echo "Building infinigpu-host --release..."
      (cd "$ROOT_DIR" && cargo build --release -p infinigpu-host)
    fi
    # Load TOKENKEY from parent .env if present
    if [[ -f "$ROOT_DIR/../.env" ]]; then
      TOKENKEY_VAL="$(grep -E '^TOKENKEY=' "$ROOT_DIR/../.env" | head -n1 | cut -d= -f2- || true)"
      if [[ -n "$TOKENKEY_VAL" && -z "${INFINIGPU_SECRET:-}" ]]; then
        export INFINIGPU_SECRET="$TOKENKEY_VAL"
      fi
    fi
    export RUST_LOG="${RUST_LOG:-info,infinigpu_host::dbus_bridge=debug,zbus=warn,tracing=warn}"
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
