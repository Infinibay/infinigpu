#!/usr/bin/env bash
# infiniPixel v1 WebTransport/QUIC harness — damage-aware lanes variant
# (ADR-0009 follow-on). Mirrors scripts/infinipixel-v1-test.sh's cert-gen +
# spawn-dial + log-capture scaffolding, then extends the assertion layer from
# TWO legs to FOUR:
#
#   1. handshake      (exit 10): client HANDSHAKE_OK + server log
#                                     "infiniPixel WebTransport: handshake completed"
#   2. datagram-echo  (exit 11): client DATAGRAM_ECHO_OK + server log
#                                     "infiniPixel WebTransport: datagram echoed"
#   3. tile-lane      (exit 12): client TILE_LANE_OK on stdout + server log
#                                     "infiniPixel WebTransport: damage lane=ui_static"
#                                     (reliable bidirectional stream carrying
#                                      a 16-byte DamageRect classified as
#                                      UiStatic by DamageRouter)
#   4. dynamic-lane   (exit 13): client DYNAMIC_LANE_OK on stdout + server log
#                                     "infiniPixel WebTransport: damage lane=ui_dynamic"
#                                     (unreliable datagram carrying a 16-byte
#                                      DamageRect classified as Dynamic by
#                                      DamageRouter because its area exceeds
#                                      STATIC_MAX_AREA)
#
# Each leg is asserted INDEPENDENTLY so a breakage in lane routing cannot mask
# the handshake/datagram legs and vice versa. Distinct exit codes (10/11/12/13)
# so a CI dashboard can tell the regressions apart without re-reading stderr.
#
# Intentionally a separate file from scripts/infinipixel-v1-test.sh (2-leg)
# and scripts/infinipixel-test.sh (v0 H.264/WebSocket) so v0, v1-core, and
# v1-lanes regressions show up in different harness outputs.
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

WORK="$(mktemp -d /tmp/infinipixel-v1-lanes-XXXXXX)"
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
# All FOUR signals ride the same client stdout because the client emits them in
# order: HANDSHAKE_OK → DATAGRAM_ECHO_OK → TILE_LANE_OK|FAIL → DYNAMIC_LANE_OK|FAIL.
# We capture stdout verbatim and parse each prefix afterwards so any single
# broken leg cannot mask the others.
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

echo "   client stdout:"
echo "$CLIENT_OUT" | sed 's/^/     /'

# ---- wait briefly so the server-side accept loop has time to log all FOUR
#      marks (handshake + datagram echo + ui_static + ui_dynamic) after the
#      client returns. The accept thread and per-session task are spawned in
#      wt_server.rs::serve; their log lines land in demo.log shortly after
#      the client prints its contracts. ----
sleep 0.5

# ============================================================
# Assertion layer — 4 independent legs, each with two boolean
# checks (client stdout contract + server log mark).
# ============================================================

# ---- leg #1: handshake (exit 10 on FAIL) ----
HANDSHAKE_CLIENT_OK="no"
[[ "$CLIENT_OUT" == HANDSHAKE_OK* ]] && HANDSHAKE_CLIENT_OK="yes"

HANDSHAKE_LINE="$(grep -E 'infiniPixel WebTransport: handshake completed' "$WORK/demo.log" || true)"
[[ -n "$HANDSHAKE_LINE" ]] && HANDSHAKE_SERVER_OK="yes" || HANDSHAKE_SERVER_OK="no"

# ---- leg #2: datagram-echo (exit 11 on FAIL) ----
DATAGRAM_CLIENT_OK="no"
[[ "$CLIENT_OUT" == *DATAGRAM_ECHO_OK* ]] && DATAGRAM_CLIENT_OK="yes"

DATAGRAM_LINE="$(grep -E 'infiniPixel WebTransport: datagram echoed' "$WORK/demo.log" || true)"
[[ -n "$DATAGRAM_LINE" ]] && DATAGRAM_SERVER_OK="yes" || DATAGRAM_SERVER_OK="no"

# ---- leg #3: tile-lane — reliable bi stream carrying a UiStatic DamageRect ----
# Server marks the lane with `damage lane=ui_static` (wt_server.rs L401) when
# the per-session task opens a bidirectional stream, writes the 16-byte
# DamageRect payload, and finishes. Client must see ≥1 `accept_bi()` resolve
# with a fully-read payload, hence `TILE_LANE_OK: tiles=N bytes=M` (N≥1, M>0).
TILE_CLIENT_OK="no"
[[ "$CLIENT_OUT" == *TILE_LANE_OK:* ]] && TILE_CLIENT_OK="yes"

TILE_LINE="$(grep -E 'infiniPixel WebTransport: damage lane=ui_static' "$WORK/demo.log" || true)"
[[ -n "$TILE_LINE" ]] && TILE_SERVER_OK="yes" || TILE_SERVER_OK="no"

# ---- leg #4: dynamic-lane — unreliable datagram carrying a Dynamic DamageRect ----
# Server marks the lane with `damage lane=ui_dynamic` (wt_server.rs L350) when
# the per-session task routes a 16-byte DamageRect through `send_datagram`
# because `DamageRouter::classify` returned Dynamic (area > STATIC_MAX_AREA).
# Client must see ≥1 extra datagram (beyond the initial echo), hence
# `DYNAMIC_LANE_OK: rects=N bytes=M` (N≥1).
DYNAMIC_CLIENT_OK="no"
[[ "$CLIENT_OUT" == *DYNAMIC_LANE_OK:* ]] && DYNAMIC_CLIENT_OK="yes"

DYNAMIC_LINE="$(grep -E 'infiniPixel WebTransport: damage lane=ui_dynamic' "$WORK/demo.log" || true)"
[[ -n "$DYNAMIC_LINE" ]] && DYNAMIC_SERVER_OK="yes" || DYNAMIC_SERVER_OK="no"

echo
echo ">> demo log highlights:"
grep -E 'infiniPixel WebTransport' "$WORK/demo.log" | sed 's/^/     /' || true

# ============================================================
# PASS: all 4 legs clean (8 booleans: 4 client + 4 server)
# ============================================================
if [[ "$HANDSHAKE_CLIENT_OK" == "yes" \
   && "$HANDSHAKE_SERVER_OK" == "yes" \
   && "$DATAGRAM_CLIENT_OK"  == "yes" \
   && "$DATAGRAM_SERVER_OK"  == "yes" \
   && "$TILE_CLIENT_OK"      == "yes" \
   && "$TILE_SERVER_OK"      == "yes" \
   && "$DYNAMIC_CLIENT_OK"   == "yes" \
   && "$DYNAMIC_SERVER_OK"   == "yes" ]]; then
    echo
    echo "PASS: infiniPixel v1 WebTransport end-to-end (4/4 legs)."
    echo "      handshake"
    echo "        client contract : $(grep -oE 'HANDSHAKE_OK: [^ ]+ [^ ]+' <<<"$CLIENT_OUT" || echo 'HANDSHAKE_OK')"
    echo "        server log line : $HANDSHAKE_LINE"
    echo "      datagram-echo"
    echo "        client contract : $(grep -oE 'DATAGRAM_ECHO_OK: [^ ]+ [^ ]+' <<<"$CLIENT_OUT")"
    echo "        server log line : $DATAGRAM_LINE"
    echo "      tile-lane (reliable bi stream, UiStatic DamageRect)"
    echo "        client contract : $(grep -oE 'TILE_LANE_OK: [^ ]+ [^ ]+' <<<"$CLIENT_OUT")"
    echo "        server log line : $TILE_LINE"
    echo "      dynamic-lane (unreliable datagram, Dynamic DamageRect)"
    echo "        client contract : $(grep -oE 'DYNAMIC_LANE_OK: [^ ]+ [^ ]+' <<<"$CLIENT_OUT")"
    echo "        server log line : $DYNAMIC_LINE"
    echo "      cert            : $WORK/c.pem (ECDSA P-256, 14-day validity)"
    echo "      fingerprint     : $FP"
    exit 0
fi

# ============================================================
# FAIL: report each leg independently with distinct exit codes
# ============================================================
echo
echo "FAIL: v1 WebTransport lanes harness (4-leg)."
echo "  handshake"
echo "    client_ok  = $HANDSHAKE_CLIENT_OK   (expected: HANDSHAKE_OK on stdout)"
echo "    server_log = $HANDSHAKE_SERVER_OK   (expected: 'infiniPixel WebTransport: handshake completed')"
echo "  datagram-echo"
echo "    client_ok  = $DATAGRAM_CLIENT_OK    (expected: DATAGRAM_ECHO_OK on stdout)"
echo "    server_log = $DATAGRAM_SERVER_OK    (expected: 'infiniPixel WebTransport: datagram echoed')"
echo "  tile-lane"
echo "    client_ok  = $TILE_CLIENT_OK        (expected: TILE_LANE_OK: tiles=N bytes=M on stdout)"
echo "    server_log = $TILE_SERVER_OK        (expected: 'infiniPixel WebTransport: damage lane=ui_static')"
echo "  dynamic-lane"
echo "    client_ok  = $DYNAMIC_CLIENT_OK     (expected: DYNAMIC_LANE_OK: rects=N bytes=M on stdout)"
echo "    server_log = $DYNAMIC_SERVER_OK     (expected: 'infiniPixel WebTransport: damage lane=ui_dynamic')"

# Distinct exit codes so a CI dashboard can tell the regressions apart without
# re-reading stderr. Priority order: handshake > datagram > tile > dynamic,
# so a cascade failure surfaces the most upstream broken leg first.
if [[ "$HANDSHAKE_CLIENT_OK" == "no" || "$HANDSHAKE_SERVER_OK" == "no" ]]; then
    EXIT_CODE=10   # handshake leg failed (the most upstream gate)
elif [[ "$DATAGRAM_CLIENT_OK" == "no" || "$DATAGRAM_SERVER_OK" == "no" ]]; then
    EXIT_CODE=11   # handshake clean, but datagram-echo leg failed
elif [[ "$TILE_CLIENT_OK" == "no" || "$TILE_SERVER_OK" == "no" ]]; then
    EXIT_CODE=12   # handshake+datagram clean, but tile-lane failed
elif [[ "$DYNAMIC_CLIENT_OK" == "no" || "$DYNAMIC_SERVER_OK" == "no" ]]; then
    EXIT_CODE=13   # only the dynamic-lane leg failed
else
    EXIT_CODE=1    # defensive: above branches should have caught any failure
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
