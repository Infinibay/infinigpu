#!/usr/bin/env bash
# infiniPixel v1 WebTransport/QUIC harness (ADR-0009):
# build the feature-gated v1 binaries, run the demo server in the background,
# run the matching client, and assert TWO independent end-to-end signals:
#   1. handshake: client contract HANDSHAKE_OK on stdout + server log
#      "infiniPixel WebTransport: handshake completed"
#   2. datagram : client contract DATAGRAM_ECHO_OK on stdout + server log
#      "infiniPixel WebTransport: datagram echoed"
# Each signal is asserted separately so a handshake break and a datagram break
# show up as distinct failure modes in the logs and as distinct exit codes
# (10 = handshake leg failed, 11 = datagram leg failed, 1 = client never
# reached HANDSHAKE_OK). Exits non-zero on any failure.
#
# This script is intentionally a separate file from scripts/infinipixel-test.sh
# so v0 (H.264/WebSocket, default features) and v1 (WebTransport/QUIC,
# --features transport-webtransport) regressions show up in different harness
# outputs and cannot mask each other. Don't fold them together.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-4443}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
URL_HOST="${URL_HOST:-127.0.0.1}"
command -v openssl >/dev/null || { echo "!! openssl required (to mint the self-signed ECDSA P-256 dev cert)"; exit 1; }
command -v cargo   >/dev/null || { echo "!! cargo required"; exit 1; }

# ---- build the feature-gated v1 binaries ----
cargo build -p infinigpu-pixel --features transport-webtransport
DEMO=target/debug/infinigpu-pixel-wt-demo
CLIENT=target/debug/infinigpu-pixel-wt-client
test -x "$DEMO"   || { echo "!! $DEMO not built";   exit 1; }
test -x "$CLIENT" || { echo "!! $CLIENT not built"; exit 1; }

WORK="$(mktemp -d /tmp/infinipixel-v1-XXXXXX)"
trap 'kill ${DEMOPID:-0} 2>/dev/null || true; rm -rf "$WORK"' EXIT

# ---- mint a fresh self-signed ECDSA P-256 cert wtransport will accept ----
# wtransport's ServerHashVerification requires ECDSA-secp256r1 + validity ≤14d.
openssl req -x509 \
    -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 \
    -keyout "$WORK/k.pem" -out "$WORK/c.pem" \
    -days 14 -nodes -subj "/CN=${URL_HOST}" 2>/dev/null
FP="$(openssl x509 -in "$WORK/c.pem" -noout -fingerprint -sha256 \
        | sed 's/^[^=]*=//')"
[[ -n "$FP" ]] || { echo "!! could not parse cert fingerprint"; exit 1; }
echo ">> minted cert: $WORK/c.pem fingerprint=$FP"

# ---- start the streamer ----
RUST_LOG=info "$DEMO" \
    --bind-host "$BIND_HOST" --wt-port "$PORT" \
    --cert "$WORK/c.pem" --key "$WORK/k.pem" \
    >"$WORK/demo.log" 2>&1 &
DEMOPID=$!
sleep 2.0
kill -0 "$DEMOPID" 2>/dev/null || {
    echo "!! demo failed to start"; cat "$WORK/demo.log"; exit 1; }

# ---- dial the matching client; capture stdout contract ----
# Both signals ride the same client stdout because the client emits them in
# order: HANDSHAKE_OK first, then DATAGRAM_ECHO_OK (or DATAGRAM_ECHO_FAIL).
# We capture stdout verbatim and parse both prefixes afterwards so a datagram
# break can't mask a handshake break and vice versa.
echo ">> dialing infinigpu-pixel-wt-client https://${URL_HOST}:${PORT} ..."
CLIENT_OUT="$(RUST_LOG=warn "$CLIENT" \
    --url "https://${URL_HOST}:${PORT}" --fingerprint "$FP" 2>"$WORK/client.err")" || {
        echo "FAIL: wt-client exited non-zero (no HANDSHAKE_OK on stdout)."
        echo "  exit_code   = $?"
        echo "  client_ok   = no"
        echo "--- client stdout ---"
        echo "$CLIENT_OUT" | sed 's/^/  /'
        echo "--- client stderr ---"
        sed 's/^/  /' "$WORK/client.err"
        echo "--- demo log ---"
        sed 's/^/  /' "$WORK/demo.log"
        exit 1; }

echo "   client stdout: $CLIENT_OUT"

# ---- wait briefly so the server-side accept loop has time to log both
#      the completed handshake AND the echoed datagram after the client
#      returns. The accept thread and the per-session task are spawned in
#      wt_server.rs::serve; their log lines land in demo.log shortly after
#      the client prints its contracts. ----
sleep 0.5

# ---- assertion #1: handshake leg (independent) ----
HANDSHAKE_CLIENT_OK="no"
[[ "$CLIENT_OUT" == HANDSHAKE_OK* ]] && HANDSHAKE_CLIENT_OK="yes"

HANDSHAKE_LINE="$(grep -E 'infiniPixel WebTransport: handshake completed' "$WORK/demo.log" || true)"
[[ -n "$HANDSHAKE_LINE" ]] && HANDSHAKE_SERVER_OK="yes" || HANDSHAKE_SERVER_OK="no"

# ---- assertion #2: datagram leg (independent) ----
DATAGRAM_CLIENT_OK="no"
[[ "$CLIENT_OUT" == *DATAGRAM_ECHO_OK* ]] && DATAGRAM_CLIENT_OK="yes"

DATAGRAM_LINE="$(grep -E 'infiniPixel WebTransport: datagram echoed' "$WORK/demo.log" || true)"
[[ -n "$DATAGRAM_LINE" ]] && DATAGRAM_SERVER_OK="yes" || DATAGRAM_SERVER_OK="no"

echo
echo ">> demo log highlights:"
grep -E 'infiniPixel WebTransport' "$WORK/demo.log" | sed 's/^/     /' || true

# ---- PASS: both legs clean ----
if [[ "$HANDSHAKE_CLIENT_OK" == "yes" \
   && "$HANDSHAKE_SERVER_OK" == "yes" \
   && "$DATAGRAM_CLIENT_OK"  == "yes" \
   && "$DATAGRAM_SERVER_OK"  == "yes" ]]; then
    echo
    echo "PASS: infiniPixel v1 WebTransport end-to-end."
    echo "      handshake"
    echo "        client contract : $CLIENT_OUT"
    echo "        server log line : $HANDSHAKE_LINE"
    echo "      datagram"
    echo "        client contract : $(grep -oE 'DATAGRAM_ECHO_OK: [^ ]+ [^ ]+' <<<"$CLIENT_OUT")"
    echo "        server log line : $DATAGRAM_LINE"
    echo "      cert            : $WORK/c.pem (ECDSA P-256, 14-day validity)"
    echo "      fingerprint     : $FP"
    exit 0
fi

# ---- FAIL: report which leg(s) broke so the operator sees distinct failures ----
echo
echo "FAIL: v1 WebTransport harness."
echo "  handshake"
echo "    client_ok  = $HANDSHAKE_CLIENT_OK   (expected: HANDSHAKE_OK on stdout)"
echo "    server_log = $HANDSHAKE_SERVER_OK   (expected: 'infiniPixel WebTransport: handshake completed')"
echo "  datagram"
echo "    client_ok  = $DATAGRAM_CLIENT_OK    (expected: DATAGRAM_ECHO_OK on stdout)"
echo "    server_log = $DATAGRAM_SERVER_OK    (expected: 'infiniPixel WebTransport: datagram echoed')"

# Distinguish handshake leg vs datagram leg vs both: distinct exit codes so a
# CI dashboard can tell the regressions apart without re-reading stderr.
if [[ "$HANDSHAKE_CLIENT_OK" == "no" || "$HANDSHAKE_SERVER_OK" == "no" ]]; then
    EXIT_CODE=10   # handshake leg failed
elif [[ "$DATAGRAM_CLIENT_OK" == "no" || "$DATAGRAM_SERVER_OK" == "no" ]]; then
    EXIT_CODE=11   # handshake clean but datagram leg failed
else
    EXIT_CODE=1    # defensive: above branch should have caught any failure
fi

echo
echo "--- demo log (tail 80) ---"
tail -n 80 "$WORK/demo.log" | sed 's/^/  /'
echo
echo "--- client stderr (tail 80) ---"
tail -n 80 "$WORK/client.err" | sed 's/^/  /'
echo
echo "exit $EXIT_CODE"
exit "$EXIT_CODE"
