#!/usr/bin/env bash
# infiniPixel HEVC smoke test (no browser): start pixel_demo with --codec hevc, connect a
# Node client speaking the infiniPixel protocol, and prove (a) the server writes the HEVC
# codec id (byte 6 = 2) into FrameHeader, (b) the access units really are HEVC (NAL type 33
# VPS/SPS present), and (c) ffmpeg can decode the collected bytes as a valid HEVC stream.
#
# This is the half of audit 34's smoke test that runs without a browser — it proves the
# SERVER side of the wire contract. The browser-side regression (infinipixel.html ignoring
# u8[6]) is fixed in the same audit's step 1; this script's only client-side assertion is
# the byte-6 read in client.mjs, which is what the browser now does too.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-8092}"
W="${W:-960}"; H="${H:-540}"; FPS="${FPS:-30}"; N="${N:-60}"
command -v ffmpeg >/dev/null || { echo "!! ffmpeg required"; exit 1; }
command -v node   >/dev/null || { echo "!! node (>=21, global WebSocket) required"; exit 1; }

cargo build -q -p infinigpu-pixel
DEMO=target/debug/infinigpu-pixel-demo

WORK="$(mktemp -d /tmp/infinipixel-hevc-XXXXXX)"
trap 'kill ${DEMOPID:-0} 2>/dev/null || true; rm -rf "$WORK"' EXIT

# Skip early if no HEVC encoder is available — pixel_demo falls back gracefully today, but
# the smoke test's whole point is to exercise the HEVC path end-to-end. We write to a
# tempfile (instead of `ffmpeg ... | grep -qE`) because ffmpeg returns SIGPIPE=141 on the
# short-circuit `grep -q`, and `set -o pipefail` then makes the probe look like a failure.
ffmpeg -hide_banner -encoders 2>/dev/null >"$WORK/_encoders.txt" || true
if ! grep -qE 'libx265[[:space:]]+libx265' "$WORK/_encoders.txt"; then
    echo "SKIP: ffmpeg has no libx265 encoder (HEVC path not exercisable in this env)"
    exit 0
fi

# ---- start the streamer with HEVC explicitly selected ----
RUST_LOG=warn "$DEMO" --width "$W" --height "$H" --fps "$FPS" --port "$PORT" \
    --codec hevc >"$WORK/demo.log" 2>&1 &
DEMOPID=$!
sleep 1.5
kill -0 "$DEMOPID" 2>/dev/null || { echo "!! demo failed to start:"; cat "$WORK/demo.log"; exit 1; }

# ---- Node client speaking the infiniPixel protocol, asserting the HEVC wire contract ----
cat >"$WORK/client.mjs" <<'JS'
import fs from 'node:fs';
const [port, nframes, out] = [process.argv[2], parseInt(process.argv[3]), process.argv[4]];
const MAGIC = 0x49504958, HDR = 32;
const WIRE_H264 = 1, WIRE_HEVC = 2;
// Minimal HEVC NAL scan: 3-byte start code + 0x42 0x01 = VPS (32) / SPS (33).
// For the smoke test we only need to know "the stream is HEVC", not which sub-NAL.
const isHevcVpsSps = (au) => {
  for (let i = 0; i + 4 < au.length; i++) {
    if (au[i] === 0 && au[i + 1] === 0 && au[i + 2] === 1
        && au[i + 3] === 0x42 && au[i + 4] === 0x01) return true;
  }
  return false;
};
const chunks = []; let got = 0, keyframes = 0, w = 0, h = 0;
let firstKeyCodec = -1, sawHevcVpsSps = false;
const ws = new WebSocket(`ws://127.0.0.1:${port}`);
ws.binaryType = 'arraybuffer';
const done = (code, msg) => { if (msg) console.error(msg); try { ws.close(); } catch {} process.exit(code); };
ws.onerror = (e) => done(4, 'ws error: ' + (e.message || e));
setTimeout(() => done(5, `timeout: only got ${got}/${nframes} frames`), 30000);
ws.onmessage = (ev) => {
  const dv = new DataView(ev.data), u8 = new Uint8Array(ev.data);
  if (dv.getUint32(0, true) !== MAGIC) return done(3, 'bad magic');
  const flags = u8[5], codec = u8[6];
  w = dv.getUint16(12, true); h = dv.getUint16(14, true);
  const plen = dv.getUint32(24, true);
  const au = u8.subarray(HDR, HDR + plen);
  if (flags & 1) { keyframes++; if (firstKeyCodec < 0) firstKeyCodec = codec; }
  if (isHevcVpsSps(au)) sawHevcVpsSps = true;
  chunks.push(Buffer.from(au));
  if (++got >= nframes) {
    fs.writeFileSync(out, Buffer.concat(chunks));
    console.log(`OK frames=${got} keyframes=${keyframes} dims=${w}x${h} first_key_codec=${firstKeyCodec} hevc_vps_sps=${sawHevcVpsSps} bytes=${Buffer.concat(chunks).length}`);
    done(0);
  }
};
JS

echo ">> connecting infiniPixel client (collecting $N HEVC access units)…"
CLIENT_OUT="$(node "$WORK/client.mjs" "$PORT" "$N" "$WORK/stream.265")" || {
    echo "FAIL: client error: $CLIENT_OUT"; cat "$WORK/demo.log"; exit 1; }
echo "   $CLIENT_OUT"
CLIENT_KF="$(echo "$CLIENT_OUT" | grep -oE 'keyframes=[0-9]+' | cut -d= -f2)"
CLIENT_CODEC="$(echo "$CLIENT_OUT" | grep -oE 'first_key_codec=[0-9]+' | cut -d= -f2)"
CLIENT_VPS="$(echo "$CLIENT_OUT" | grep -oE 'hevc_vps_sps=(true|false)' | cut -d= -f2)"
CLIENT_DIMS="$(echo "$CLIENT_OUT" | grep -oE 'dims=[0-9]+x[0-9]+' | cut -d= -f2)"

# ---- prove the collected stream is valid, decodable HEVC ----
DIMS="$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height -of csv=p=0 "$WORK/stream.265" 2>/dev/null)"
NF="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$WORK/stream.265" 2>/dev/null || echo 0)"
ffmpeg -hide_banner -loglevel error -f hevc -i "$WORK/stream.265" -vf "select=eq(n\,20)" -frames:v 1 -y /tmp/infinipixel-hevc-frame.png 2>/dev/null || true

echo
echo ">> ffprobe: $DIMS decoded_frames=$NF"

if [[ "$DIMS" == *"hevc,${W},${H}" && "${CLIENT_KF:-0}" -ge 1 \
      && "${CLIENT_CODEC:-0}" == "2" && "${CLIENT_VPS:-false}" == "true" \
      && "${NF:-0}" -ge 1 && "$CLIENT_DIMS" == "${W}x${H}" ]]; then
    echo
    echo "PASS: infiniPixel streamed valid HEVC over its own protocol/WebSocket."
    echo "      - $N access units received, keyframes=$CLIENT_KF, first_key codec byte=$CLIENT_CODEC (=HEVC);"
    echo "      - HEVC VPS+SPS NAL observed on the wire."
    echo "      - ffmpeg decoded $NF frames at ${W}x${H} from the collected stream."
    echo "      Viewable decoded frame: /tmp/infinipixel-hevc-frame.png"
else
    echo "FAIL: ffprobe=$DIMS (want hevc,${W},${H}) client_dims=$CLIENT_DIMS"
    echo "      kf=$CLIENT_KF codec_byte=$CLIENT_CODEC (want 2) vps_sps=$CLIENT_VPS decoded=$NF"
    cat "$WORK/demo.log"; exit 1
fi