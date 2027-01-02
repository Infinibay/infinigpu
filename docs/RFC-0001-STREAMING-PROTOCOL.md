```text
InfiniBay Architecture Working Group                            RFC 0001
Category: Standards Track                                    Version: 1
Revision: 1.2 (NVENC Quality, Persistent HPRS, & Errata)    January 2027
Status: Normative
```

# RFC-0001: The InfiniGPU Low-Latency Interactive Streaming Protocol (v1)

## Abstract

This document specifies Version 1 of the InfiniGPU Interactive Streaming Protocol, an ultra-low-latency remote desktop, virtualized display, audio, input, peripheral redirection, and zero-copy GPU present protocol suite. It defines:

1. The full-duplex TCP / TLS 1.2–1.3 client-server wire framing protocol (`IGPU` v1), authentication ticket formats, and all 28 message opcodes.
2. Normative H.264 / HEVC / AV1 bitstream, zero-reorder Video Usability Information (VUI), Group of Pictures (GOP), Video Buffering Verifier (VBV), Adaptive Bitrate (ABR), transmission pacing, and client decoding contracts.
3. The local hypervisor shared-memory capture protocols for video (`HFB0` v1) and bidirectional PCM audio (`HAU0` v1), and the Unix-domain hypervisor control NDJSON channel.
4. The local zero-copy GPU swapchain present IPC protocol (`HPRS` v1) over `AF_UNIX SOCK_SEQPACKET` with file descriptor passing.
5. The client pointer visibility state machine, multi-vendor GPU scheduling and staging tiers, HTTP/1.1 control plane API, and protocol conformance test suite.

This specification is language-agnostic. Any host or client implementation conforming strictly to this document will interoperate byte-for-byte with every other conforming implementation.

---

## Table of Contents

1. [Conventions and Terminology](#1-conventions-and-terminology)
2. [System Architecture and End-to-End Message Flow](#2-system-architecture-and-end-to-end-message-flow)
3. [Transport Layer and Wire Framing (`IGPU` v1)](#3-transport-layer-and-wire-framing-igpu-v1)
4. [Authentication, Ticket Formats, Scopes, and Connection URIs](#4-authentication-ticket-formats-scopes-and-connection-uris)
5. [Session Lifecycle and Concurrency State Machine](#5-session-lifecycle-and-concurrency-state-machine)
6. [Message Opcode Registry and Payload Wire Formats](#6-message-opcode-registry-and-payload-wire-formats)
7. [Video Bitstream, Zero-Reorder VUI, Rate Control, and Recovery Contract](#7-video-bitstream-zero-reorder-vui-rate-control-and-recovery-contract)
8. [Transmission Pacing and Client Decode Pipeline Contract](#8-transmission-pacing-and-client-decode-pipeline-contract)
9. [Local Hypervisor Capture Protocols (`HFB0`, `HAU0`, and Control NDJSON)](#9-local-hypervisor-capture-protocols-hfb0-hau0-and-control-ndjson)
10. [Client Pointer Visibility State Machine](#10-client-pointer-visibility-state-machine)
11. [Zero-Copy GPU Swapchain Present Protocol (`HPRS` v1)](#11-zero-copy-gpu-swapchain-present-protocol-hprs-v1)
12. [Multi-Vendor GPU Discovery, Staging Tiers, and Elastic VRAM Budgeting](#12-multi-vendor-gpu-discovery-staging-tiers-and-elastic-vram-budgeting)
13. [Control Plane HTTP/1.1 Interface](#13-control-plane-http11-interface)
14. [Security Considerations](#14-security-considerations)
15. [Protocol Conformance and Interoperability Test Matrix](#15-protocol-conformance-and-interoperability-test-matrix)
16. [Revision History and Errata](#16-revision-history-and-errata)

---

## 1. Conventions and Terminology

The key words **"MUST"**, **"MUST NOT"**, **"REQUIRED"**, **"SHALL"**, **"SHALL NOT"**, **"SHOULD"**, **"SHOULD NOT"**, **"RECOMMENDED"**, **"MAY"**, and **"OPTIONAL"** in this document are to be interpreted as described in RFC 2119.

- **Byte Order**: Unless explicitly stated otherwise, all multi-byte integers across `IGPU`, `HFB0`, `HAU0`, and `HPRS` are encoded in **little-endian** byte order (`u16 LE`, `u32 LE`, `u64 LE`, `i32 LE`).
- **Bit Numbering**: Bit `0` is the least significant bit (LSB, value `1 << 0`).
- **Strings**: All text strings in JSON payloads and binary length-prefixed fields MUST be valid UTF-8.
- **Host**: The streaming server process co-located with the hypervisor and host GPU(s), listening on the streaming port (default TCP `9443`) and control HTTP port (default TCP `9444`).
- **Viewer**: An interactive remote display client connecting with `client_kind = "viewer"`.
- **Guest Peer**: A guest-side GPU remoting ICD (`"guest_icd"`) or guest agent (`"guest_agent"`).
- **VMM**: The virtual machine monitor managing guest vCPUs, virtual block/display/audio/input devices, and exposing `HFB0`, `HAU0`, and the Unix control socket.
- **GPU Execution Peer**: The out-of-process Vulkan/CUDA execution service that presents rendered 3D swapchain images directly to the Host over `HPRS`.

---

## 2. System Architecture and End-to-End Message Flow

The protocol suite connects four logical roles over well-defined local and network boundaries:

```text
+-------------------------------------------------------------------------+
|                           Guest OS (VM)                                 |
|  [2D Display / Cursor]  [Audio HDA]  [HID Input]  [3D Vulkan / DXVK]   |
+-----------+------------------+------------+---------------+-------------+
            |                  |            |               |
            v                  v            ^               v
+-----------------------------------+   +---------------------------------+
|         Hypervisor (VMM)          |   |      GPU Execution Peer         |
|  - HFB0 SHM (/dev/shm/.../<vm>.fb)|   |  - Host Vulkan 1.3 Execution    |
|  - HAU0 SHM (/dev/shm/.../.audio) |   |  - External Memory FD Export    |
|  - Control Socket (<vm>.ctl)      |   +----------------+----------------+
|    NDJSON ops + eventfd wake      |                    |
+-----+-------------+--------+------+                    | HPRS v1
      | HFB0        | HAU0   | .ctl                      | AF_UNIX SEQPACKET
      | MAP_SHARED  | SPSC   | NDJSON                    | + SCM_RIGHTS FD
      v             v        v                           v
+-------------------------------------------------------------------------+
|                     Streaming Host (:9443 / :9444)                      |
|  [Control HTTP :9444]   [HPRS Server]   [RX Task] <---> [TX Task]       |
|   /health /telemetry     zero-copy       Ping->Pong      HPRS / HFB0    |
|   /vm/:id/*              VRAM slots      Input coalesce  -> HW Encoder  |
|                                          BitrateFeedback -> sendmsg()   |
+-----------------------------------+-------------------------------------+
                                    |
                                    | IGPU v1 over TCP / TLS 1.2-1.3 (:9443)
                                    | 16B FrameHeader + Binary/JSON payloads
                                    v
+-------------------------------------------------------------------------+
|                        Interactive Viewer Client                        |
|  [Network I/O] ---> [Bounded Queue >= 64] ---> [Dedicated Decoder]      |
|   Ping / Input       (NEVER drop P-frames)      Zero-reorder VUI        |
|   BitrateFeedback                               HW Decode + SIMD CSC    |
|                                                        |                |
|                                                        v                |
|                                               [Latest-Frame Slot]       |
|                                                (drop ONLY here)         |
|                                                        |                |
|                                                        v                |
|                                               [Window Presenter]        |
|                                                Cursor Policy + Warm Mem |
+-------------------------------------------------------------------------+
```

---

## 3. Transport Layer and Wire Framing (`IGPU` v1)

### 3.1 Transport Binding

- The streaming protocol runs over a reliable, ordered byte stream: **TCP** (loopback/development only with explicit client opt-in) or **TLS 1.2 / TLS 1.3 over TCP** (default port `9443`; **TLS 1.3 RECOMMENDED**). Conforming clients **MUST** fail closed on plaintext non-loopback endpoints unless plaintext is explicitly opted in.
- Both endpoints **MUST** enable `TCP_NODELAY` (`IPPROTO_TCP`, option value `1`) immediately upon connection establishment.
- Hosts **SHOULD** configure `SO_SNDBUF` and `SO_RCVBUF` to at least `1_048_576` bytes (1 MiB) on accepted viewer connections.
- Hosts **MUST** suppress `SIGPIPE` on socket writes (e.g., passing `MSG_NOSIGNAL`) so abrupt peer disconnects never terminate the host process.
- When TLS 1.3 is enabled, plaintext record framing respects the RFC 8446 maximum record plaintext size of `16_384` bytes (`32_768`-byte raw transport staging buffer).

> **Rationale / Failure Modes Prevented**: Without `TCP_NODELAY`, Linux delayed ACK interacts with Nagle's algorithm to inject 40 ms stalls on small `Ping`/`Pong`, `InputEvent`, and small P-frame writes.

### 3.2 16-Byte Wire `FrameHeader` Format

Every message in both directions is encapsulated in a fixed 16-byte header followed immediately by `payload_len` bytes of payload:

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|      0x49 ('I')   |  0x47 ('G')   |  0x50 ('P')   | 0x55 ('U')|  0..3: magic
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|   version (1)     |   msg_type    |         flags (LE)        |  4..7: ver, op, flags
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       payload_len (u32 LE)                    |  8..11: payload length
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                           seq (u32 LE)                        | 12..15: sequence number
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      payload (payload_len bytes) ...          | 16..
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

| Offset | Size | Type | Field | Normative Rules |
|---:|---:|---|---|---|
| `0` | 4 | `[u8; 4]` | `magic` | **MUST** equal `[0x49, 0x47, 0x50, 0x55]` (`"IGPU"`, `0x55504749` LE). Any mismatch **MUST** fail with `InvalidMagic`. |
| `4` | 1 | `u8` | `version` | **MUST** equal `1`. Any other value **MUST** fail with `UnsupportedVersion`. |
| `5` | 1 | `u8` | `msg_type` | **MUST** be one of the 28 defined opcodes in Section 6.1. Unknown values **MUST** fail with `UnknownMsgType`. |
| `6` | 2 | `u16 LE` | `flags` | Reserved frame-level flags; senders **MUST** set `0` in v1. |
| `8` | 4 | `u32 LE` | `payload_len` | Exact byte count of payload following byte 15. Subject to pre-auth/post-auth caps (Section 3.3). |
| `12` | 4 | `u32 LE` | `seq` | Monotonic per-direction frame sequence counter. `Pong` (`0x41`) and `AuthAck` (`0x02`) **MUST** echo the corresponding request's `seq`. |

### 3.3 Framing Limits and Wire Error Conditions

Endpoints **MUST** validate `payload_len` from the 16-byte header **BEFORE** allocating any payload buffer:

| Limit | Value (Bytes) | Scope |
|---|---:|---|
| `HEADER_LEN` | `16` | Fixed wire header |
| `PRE_AUTH_MAX_PAYLOAD_LEN` | `16_384` (16 KiB) | First frame (`AuthHello`) prior to authentication |
| `MAX_PAYLOAD_LEN` | `67_108_864` (64 MiB) | Any authenticated post-auth frame |
| `MAX_CLIPBOARD_BYTES` | `16_777_216` (16 MiB) | Raw clipboard payload data |
| `MAX_CURSOR_RGBA_BYTES` | `262_144` (256 KiB) | `256 * 256 * 4` RGBA8888 cursor pixels |
| `INCREMENTAL_READ_THRESHOLD` | `65_536` (64 KiB) | Recommended incremental chunk read threshold |

Standard wire-layer error categories:
- `InvalidMagic`, `UnsupportedVersion`, `UnknownMsgType`, `PayloadTooLarge`, `Truncated`, `InvalidUtf8`, and `InvalidPayload` (covering cursor dimension/length mismatches, invalid USB slots, invalid codec/enum tags, and malformed framing).

### 3.4 Wire Protocol Version Negotiation and Rejection

- In `IGPU` v1, protocol version negotiation is **strict exact-match** on `FrameHeader.version` (offset `4`, `PROTOCOL_VERSION = 1`). Neither `AuthHello` (`0x01`) nor `AuthAck` (`0x02`) carries a separate JSON `protocol_version` field.
- When a host receives an initial frame whose `FrameHeader.version != 1`, it **MUST** reject the frame with `UnsupportedVersion(peer_version)`, log the mismatched peer version and peer address unconditionally at **WARN or ERROR** severity, release the connection slot, and close the connection. (A multi-version server **MAY** alternatively emit a v1-framed `AuthAck { ok: false, error }` whose `error` string contains `"version"` or `"unsupported protocol"` before closing.)
- When a client receives either a frame with `FrameHeader.version != 1` (`UnsupportedVersion(server_version)`) or an `AuthAck { ok: false }` reporting an unsupported protocol version, it **MUST** classify the failure as a **fatal, non-retryable `version_mismatch`** and **MUST NOT** enter an automatic reconnect loop (see Section 13.3 for `--headless-diag` exit code `3`).

---

## 4. Authentication, Ticket Formats, Scopes, and Connection URIs

### 4.1 Pre-Auth Handshake

```text
Client                                                    Host
  |                                                        |
  |---- TCP / TLS Connect (TCP_NODELAY = 1) -------------->|
  |                                                        | (apply pre-auth timeout, e.g. 10s)
  |---- Frame(0x01 AuthHello, payload <= 16 KiB) --------->|
  |                                                        | 1. Validate frame header & JSON
  |                                                        | 2. Verify HMAC-SHA256 ticket (const-time)
  |                                                        | 3. Check expiry, single-use jti, vm_id, scope
  |                                                        | 4. Enforce listener/scope isolation
  |<--- Frame(0x02 AuthAck, seq=hello.seq) ----------------|
  |     { ok: true, session_id, codec, width, height, ... }|
  |       OR                                               |
  |     { ok: false, error: "<reason>" } -> CLOSE          |
```

- The first frame on any connection **MUST** be `AuthHello` (`0x01`).
- **Graceful `AuthAck` on Valid Framing**: Whenever the initial frame passes 16-byte `FrameHeader` validation (`payload_len <= 16_384`), if the frame is rejected for **any** reason — including unexpected non-`AuthHello` opcode, invalid UTF-8 payload, malformed `AuthHello` JSON, invalid `vm_id`, bad signature, expired ticket, replayed `jti`, wrong `vm_id`, disallowed scope, listener mismatch, or GPU/VRAM capacity exhaustion — the host **MUST** transmit an `AuthAck` (`0x02`, echoing the initial frame's `seq`) with `ok = false` and a descriptive `error` string before releasing the connection slot and closing the connection.
- **Unconditional Pre-Auth Failure Observability**: Hosts **MUST** log **every** pre-auth failure — including TCP/TLS handshake errors, raw connection-cap (`128`) rejections, wire header/framing errors (`InvalidMagic`, `UnsupportedVersion`, `UnknownMsgType`, `PayloadTooLarge`, `Truncated`, EOF/timeout), non-`AuthHello`/malformed `AuthHello` frames, and authentication/admission rejections — unconditionally at **WARN or ERROR** severity (never suppressed behind `DEBUG` flags), recording the peer address and failure reason while redacting all tickets and tokens. Connections exceeding the raw global TCP/TLS connection cap (`128`) or failing TLS/wire framing **MAY** be closed immediately without transmitting `AuthAck`.
- **Single-Use Reconnect `session_token`**: On successful `viewer` authentication, the host issues a single-use 32-byte (`64` lowercase hex characters) `session_token` bound to `vm_id` with a `900 s` TTL in `AuthAck.session_token`. On reconnect, a `viewer` client on a non-guest listener **MAY** present `AuthHello.session_token` in place of a single-use `ticket`; the host verifies `(session_token, vm_id)` in constant time and atomically consumes the token, issuing a fresh `session_token` in the new `AuthAck`. A `session_token` **MUST NEVER** authenticate a `guest_icd` or `guest_agent` client, nor any client arriving on a dedicated guest-only listener.
- When a shared signing secret is configured on the host, any development unauthenticated bypass mode **MUST** be unconditionally disabled.

### 4.2 HMAC-SHA256 Ticket Formats

Hosts **MUST** verify ticket MACs using a constant-time 32-byte equality comparison. Three canonical wire ticket encodings are defined:

1. **Structured Base64URL JSON Ticket (2-part)**:
   ```text
   <base64url_nopad(utf8_json_claims)>.<base64url_nopad(HMAC-SHA256(secret, payload_b64))>
   ```
   Claims JSON fields: `"mid"` (non-empty target VM ID), `"exp"` (epoch seconds if `<= 10_000_000_000`, else epoch milliseconds normalized as `exp / 1000`), optional `"scope"` and/or alias `"kind"` (if both are non-empty they **MUST** agree; if both are omitted or empty, defaults to `"viewer"`), and optional `"jti"` (single-use nonce; if present, replay **MUST** be rejected).
2. **Legacy Hex Ticket (3-part)**:
   ```text
   <vm_id>.<exp_secs>.<hex_lower_hmac_sha256>
   ```
   MAC is computed over `<vm_id>.<exp_secs>`, where `exp_secs` is strictly Unix epoch seconds (no millisecond normalization). Implicitly grants `viewer` scope (`0`).
3. **Scoped Hex Ticket (4-part)**:
   ```text
   <vm_id>.<exp_secs>.<scope>.<hex_lower_hmac_sha256>
   ```
   MAC is computed over `<vm_id>.<exp_secs>.<scope>`, where `exp_secs` precedes `scope` and is strictly Unix epoch seconds.

A ticket is expired if and only if `normalized_exp_secs < current_epoch_secs`.

### 4.3 Client Kinds and Scope Isolation Matrix

| Client Kind | Numeric Code | JSON String | Permitted Ticket Scopes | Dedicated Guest Listener? |
|---|---:|---|---|---|
| Viewer | `0` | `"viewer"` | `viewer (0)` ONLY | **FORBIDDEN** |
| Guest ICD | `1` | `"guest_icd"` | `guest (1)`, `guest_icd (2)` | Permitted |
| Guest Agent | `2` | `"guest_agent"` | `guest (1)`, `guest_agent (3)` | Permitted |

A `viewer` ticket (`scope = 0`) **MUST NEVER** authenticate a `guest_icd` or `guest_agent` client, and a `viewer` client **MUST NEVER** be accepted on a dedicated guest-only listener.

### 4.4 Connection URI and `.infinibay` Connection File Format

- **Canonical URI Scheme**: `infinibay://connect?<query>` or `infinibay://connect/?<query>` (scheme and `connect` host matched ASCII case-insensitively). Permitted query parameters: required `host`, required `vm`, optional `port` (`1..=65535`, default `9443`), `ticket`, `name`, `tls` (`0|1|true|false`), `api` (`http://` or `https://` URL, `<= 512` bytes), and `token` (`1..=1024` bytes). Unknown query parameters and any query key or raw/percent-decoded value starting with `-` (argument-injection guard) **MUST** be rejected.
- **Legacy URI Scheme**: `infinigpu://[ticket@]host[:port][/<path>/<vm_id>]` (lowercase scheme).
- **Constraints**: Total URI length **MUST NOT** exceed `2048` bytes; TCP port **MUST** be in `1..=65535` (default `9443`); display names (`name`/`vm_name`) **MUST NOT** exceed `64` characters.
- **Disallowed Codepoints**: All Unicode C0/C1 control characters (`U+0000..001F`, `U+007F..009F`) and bidirectional override characters (`U+200E`, `U+200F`, `U+202A..202E`, `U+2066..2069`) **MUST** be rejected in URIs, hosts, and VM IDs; URIs **MUST** additionally reject ASCII whitespace (`0x20`, `\t`, `\n`, `\x0C`, `\r`). In display names (`name`/`vm_name`), disallowed control and bidirectional override codepoints **MUST** be stripped before display.
- **Log Redaction**: Implementations **MUST** redact the `ticket` and `token` query parameters in `infinibay://` URIs, `<ticket>@` userinfo in legacy `infinigpu://` URIs, and `session_token` values in diagnostic logs.
- **Connection File (`.infinibay`)**: UTF-8 JSON object with fields `"version": 1`, `"type": "infinigpu-connect"`, `"host"`, `"port"` (default `9443`), `"vm_id"`, optional `"vm_name"`, `"tls"` (default `true`), `"ticket"`, optional `"expires_at"`, `"delete_after_open"` (default `true`), optional `"server_url"`, and optional `"auth_token"`. Launcher-shortcut files with an empty `"ticket"` and non-empty `"server_url"` skip `"host"`/`"port"`/`"vm_id"` validation so the client opens its workspace launcher.

---

## 5. Session Lifecycle and Concurrency State Machine

### 5.1 Viewer Session State Machine

```text
  [CONNECTED]
       |  AuthHello (0x01)
       v
  [AUTHENTICATING] --(invalid/expired/scope)--> [SEND AuthAck(ok=false)] --> [CLOSED]
       |  AuthAck(ok=true)
       |  MonitorLayout(0x15)
       |  Default CursorShape(0x12)
       |  Open direct SHM media sources (~0.05 ms)
       v
  [RX_ACTIVE / ENCODER_INIT]  <== CRITICAL: RX task MUST already be polling!
       |  RX task IMMEDIATELY services:
       |    - Ping (0x40) -> Pong (0x41) in < 1 ms
       |    - InputEvent (0x20), BitrateFeedback (0x22)
       |    - VMM control channel frame_ready -> TX wakeup signal
       |  Concurrently, TX task initializes hardware encoder (~250 ms)
       v
  [FULL_DUPLEX_STREAMING]
       |  TX task: HPRS / HFB0 -> Encode -> scatter-gather sendmsg(0x10)
       |           Audio (0x11), Cursor (0x12), USB (0x61), Layout (0x15)
       |  RX task: Ping->Pong, Input coalesce, BitrateFeedback->need_idr+ABR,
       |           AudioIn (0x21), FileTransfer (0x50..0x54), USB (0x60..0x61)
       |  (on EOF / error / disconnect)
       v
  [TEARDOWN]
       1. Mark session not alive; signal wake_pipe
       2. Unpin host SHM from GPU DMA, unbind GPU ctx, destroy encoder
       3. Unregister wake_fd, close wake_pipe
       4. Unmap HFB0/HAU0 SHM, close .ctl & peripheral bridges
       5. Release VRAM/session slot -> [CLOSED]
```

### 5.2 Normative Concurrency Invariants

1. **Immediate Post-`AuthAck` RX Activation**: Immediately after sending `AuthAck(ok=true)`, `MonitorLayout`, and initial `CursorShape`, the host **MUST** start the concurrent RX loop **BEFORE** initializing the hardware video encoder or performing GPU memory registration.
2. **Fast Direct SHM Open**: When connecting to a local VMM display source, the host **SHOULD** attempt to open the canonical framebuffer and audio shared-memory paths directly first (`~0.05 ms`), querying the VMM control socket for alternate paths only if direct open fails.
3. **Decoupled TX/RX Serialization**: On full-duplex TCP connections, the TX write lock on the streaming socket **MUST ONLY** be held around the actual socket write (`send`/`sendmsg`), **NEVER** across video encoding, pixel capture, or GPU synchronization. On single-stream TLS connections where the TLS record state is non-reentrant, the session loop **MUST** interleave non-blocking incoming polls/drains with microsecond phase-locked pacing and burst `MouseMove` coalescing so `Ping` and input stay responsive.

> **Rationale / Failure Modes Prevented**: Clients transmit their first `Ping` (`0x40`) immediately upon receiving `AuthAck`. Initializing a hardware encoder (CUDA primary context + NVENC session + SHM host pinning) takes `250–300 ms`. Starting the RX loop after encoder initialization stalls all initial Pings for `~300 ms` (`p99 = 301.5 ms`, `avg = 55 ms` on loopback). Spawning the RX loop first keeps cold-connect and steady-state loopback RTT at `0.18–0.31 ms`.

---

## 6. Message Opcode Registry and Payload Wire Formats

### 6.1 Complete `MsgType` Opcode Table (28 Opcodes)

Every valid `msg_type` byte belongs to one of 7 protocol families:

| Hex | Name | Family | Dir | Encoding | Summary |
|---:|---|---|---|---|---|
| `0x01` | `AuthHello` | Auth | C -> H | JSON | Session authentication and capability negotiation |
| `0x02` | `AuthAck` | Auth | H -> C | JSON | Authentication result and negotiated stream parameters |
| `0x10` | `VideoFrame` | Media | H -> C | Binary | 26-byte video metadata + encoded bitstream (Section 6.2) |
| `0x11` | `AudioPacket` | Media | H -> C | Binary | 16-byte audio metadata + playback audio samples (Section 6.3) |
| `0x12` | `CursorShape` | Media | H -> C | Binary | 12-byte cursor metadata + RGBA8888 bitmap (Section 6.4) |
| `0x13` | `ClipboardUpdate` | Media | Bi | UTF-8 | Legacy plain UTF-8 clipboard text (`<= 1 MiB`, deprecated in favor of `0x14`) |
| `0x14` | `ClipboardData` | Media | Bi | Binary | 2-byte MIME len + UTF-8 MIME + raw clipboard payload (`<= 16 MiB`, Section 6.5) |
| `0x15` | `MonitorLayout` | Media | H -> C | JSON | Active monitor topology list (Section 6.8) |
| `0x20` | `InputEvent` | Input | C -> H | JSON | Keyboard, mouse, wheel, resize, display, clipboard, stylus (Section 6.8) |
| `0x21` | `AudioInPacket` | Input | C -> H | Binary | 16-byte audio metadata + microphone capture samples (Section 6.3) |
| `0x22` | `BitrateFeedback` | Input | C -> H | JSON | Client drop count, RTT, and target bitrate feedback (Section 6.8) |
| `0x30` | `GpuRpcRequest` | GPU RPC | C -> H | JSON | Legacy JSON GPU RPC request |
| `0x31` | `GpuRpcResponse` | GPU RPC | H -> C | JSON | Legacy JSON GPU RPC response |
| `0x32` | `VramReclaimRequest` | GPU RPC | H -> C | JSON | Elastic VRAM reclaim directive (Section 6.8) |
| `0x33` | `VramReclaimAck` | GPU RPC | C -> H | JSON | Elastic VRAM reclaim acknowledgement (Section 6.8) |
| `0x34` | `GpuVkBinReq` | GPU RPC | C -> H | Binary | Binary Vulkan RPC request |
| `0x35` | `GpuVkBinResp` | GPU RPC | H -> C | Binary | Binary Vulkan RPC response |
| `0x36` | `CudaRpcReq` | GPU RPC | C -> H | Binary | Binary CUDA driver RPC request |
| `0x37` | `CudaRpcResp` | GPU RPC | H -> C | Binary | Binary CUDA driver RPC response |
| `0x40` | `Ping` | Keepalive | Bi | JSON | RTT measurement probe (Section 6.8) |
| `0x41` | `Pong` | Keepalive | Bi | JSON | RTT measurement reply echoing `seq` & `client_ts_us` (Section 6.8) |
| `0x50` | `FileTransferStart` | File | C -> H | JSON | Initiate file upload/delete into VM shared dir (Section 6.8) |
| `0x51` | `FileTransferChunk` | File | C -> H | Binary | 4-byte `transfer_id` + raw file bytes (Section 6.6) |
| `0x52` | `FileTransferEnd` | File | C -> H | JSON | Finalize file transfer (Section 6.8) |
| `0x53` | `FileTransferAck` | File | H -> C | JSON | File transfer accept/complete/cancel/reject status (Section 6.8) |
| `0x54` | `FileTransferCancel` | File | C -> H | JSON | Cancel active file transfer (Section 6.8) |
| `0x60` | `UsbRedirControl` | USB | Bi | JSON | Attach/detach/ack/error for USB slot `0..=3` (Section 6.8) |
| `0x61` | `UsbRedirData` | USB | Bi | Binary | 1-byte USB slot + raw `usbredir` stream bytes (Section 6.7) |

*(Note: Payload formats for GPU RPC opcodes `0x30`/`0x31` and `0x34`..`0x37` are specified separately and are out of scope of RFC-0001.)*

### 6.2 `VideoFrame` (`0x10`) — Exact 42-Byte Combined Wire Layout

The 16-byte `FrameHeader` and 26-byte video metadata header form a contiguous 42-byte prefix (`VIDEO_FRAMED_HDR_LEN = 42`), allowing zero-copy scatter-gather transmission (`sendmsg([hdr42, bitstream])`):

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    FrameHeader (16 bytes)                     |  0..15: magic="IGPU", ver=1,
|             msg_type=0x10, payload_len=26+data_len            |         flags=0, seq
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                         frame_id (low)                        | 16..19 (payload 0..3)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                         frame_id (high)                       | 20..23 (payload 4..7)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       timestamp_us (low)                      | 24..27 (payload 8..11)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       timestamp_us (high)                     | 28..31 (payload 12..15)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                        encode_us (u32 LE)                     | 32..35 (payload 16..19)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|         width (u16 LE)        |        height (u16 LE)        | 36..39 (payload 20..23)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|  codec (u8)   | is_keyframe   |  encoded bitstream data ...   | 40..41 (payload 24..25), 42..
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- **`codec` values**: `0 = H264`, `1 = Hevc`, `2 = RawBgra`, `3 = Av1`. Any other byte **MUST** be rejected.
- **`is_keyframe`**: Bit `0` (`0x01`) indicates an Instantaneous Decoder Refresh (IDR) / random-access keyframe.
- **Bounds**: `data_len <= 67_108_838` (`MAX_PAYLOAD_LEN - 26`); total framed wire size `42 + data_len <= 67_108_880`.

### 6.3 `AudioPacket` (`0x11`) and `AudioInPacket` (`0x21`) — 16-Byte Payload Header

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|  codec (u8)   | channels (u8) |         flags (u16 LE)        |  0..3
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      sample_rate (u32 LE)                     |  4..7
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       timestamp_us (low)                      |  8..11
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       timestamp_us (high)                     | 12..15
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      audio sample bytes ...                   | 16.. (max 67_108_848 B)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- **`codec` values**: `0 = PcmS16Le` (signed 16-bit little-endian interleaved PCM), `1 = Opus`.
- **`flags`**: Reserved in v1; senders **MUST** set `0`.
- **Live `HAU0` Playback Chunk Cap**: When streaming live `PcmS16Le` playback from `HAU0`, hosts **MUST** align `data` to 4-byte stereo 16-bit frame boundaries (`len % 4 == 0`) and **SHOULD** cap each outbound `AudioPacket` (`0x11`) chunk to **`<= 16_384` bytes** (`16 KiB`, ~85.3 ms at 48 kHz stereo S16LE; fits within a single RFC 8446 16 KiB TLS 1.3 record while providing `> 5x` catch-up headroom per 60 Hz TX tick; see Section 9.2).

### 6.4 `CursorShape` (`0x12`) — 12-Byte Payload Header

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|         width (u16 LE)        |        height (u16 LE)        |  0..3 (each <= 256)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|       hotspot_x (u16 LE)      |       hotspot_y (u16 LE)      |  4..7
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                         flags (u32 LE)                        |  8..11 (bit 0 = visible)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|             RGBA8888 pixel data (width * height * 4)          | 12..
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- Receivers **MUST** verify `width <= 256`, `height <= 256`, and `payload.len == 12 + width * height * 4` (rejecting the packet on mismatch).

### 6.5 `ClipboardData` (`0x14`) and Legacy `ClipboardUpdate` (`0x13`)

`ClipboardData` (`0x14`) carries MIME-typed binary or text clipboard content:

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|       mime_len (u16 LE)       |    UTF-8 MIME bytes ...       |  0..2+mime_len
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                   raw clipboard bytes (<= 16 MiB) ...         |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- Receivers **MUST** verify `mime_len <= payload.len - 2`, valid UTF-8 for the MIME slice, and `raw_len <= 16_777_216` bytes (16 MiB).
- Legacy `ClipboardUpdate` (`0x13`) carries raw UTF-8 text bytes (`<= 1_048_576` bytes, 1 MiB) with no `mime_len` prefix; new implementations **SHOULD** emit `ClipboardData` (`0x14`) and **MAY** accept `0x13` for backward compatibility.

### 6.6 `FileTransferChunk` (`0x51`)

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      transfer_id (u32 LE)                     |  0..3
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    raw file bytes (<= 67_108_860 B) ...       |  4..
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- While wire framing permits chunks up to `67_108_860` bytes, conforming hosts enforce operational upload limits of **`16 MiB` (`16_777_216` bytes) per chunk**, **`2 GiB` per file**, and a **`10 GiB` default per-VM shared directory quota**.

### 6.7 `UsbRedirData` (`0x61`)

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
| slot (0..=3)  |       raw usbredir bytes (<= 67_108_863 B)    |  0..
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

- Receivers **MUST** reject or ignore any `slot >= 4` (valid slots are `0..=3`).

### 6.8 Canonical JSON Payload Schemas

- **`AuthHello` (`0x01`)**:
  ```json
  {
    "ticket": "<hmac-ticket>",
    "client_kind": "viewer" | "guest_icd" | "guest_agent",
    "vm_id": "<vm-id>",
    "preferred_gpu": 0 | null,
    "preferred_codec": "H264" | "Hevc" | "RawBgra" | "Av1" | null,
    "width": 1920 | null,
    "height": 1080 | null,
    "fps": 60 | null,
    "vram_min_mb": 2048 | null,
    "vram_max_mb": 8192 | null,
    "session_token": "<optional-reconnect-token>"
  }
  ```
  *(`vm_id` MUST be `1..=128` ASCII bytes matching `[A-Za-z0-9._-]`, MUST NOT start with `.`, and MUST NOT contain `..`.)*
- **`AuthAck` (`0x02`)**:
  ```json
  {
    "ok": true,
    "session_id": "<opaque-session-id>",
    "gpu_index": 0,
    "gpu_name": "<device-name>",
    "render_node": "/dev/dri/renderD128",
    "vram_quota_mb": 8192,
    "vram_min_mb": 2048,
    "vram_max_mb": 8192,
    "vram_current_mb": 2048,
    "codec": "H264",
    "width": 1920,
    "height": 1080,
    "fps": 60,
    "error": null,
    "session_token": "<optional-token>"
  }
  ```
  *(Negotiated `fps`: `0` defaults to `60`, otherwise clamped to `1..=240`.)*
- **`MonitorLayout` (`0x15`)**:
  ```json
  { "monitors": [{ "id": 0, "name": "Display-0", "width": 1920, "height": 1080, "x": 0, "y": 0, "primary": true }] }
  ```
- **`InputEvent` (`0x20`)** — discriminated by `"type"`:
  - `{"type":"mouse_move","x":i32,"y":i32,"absolute":bool}`
  - `{"type":"mouse_button","button":u8,"pressed":bool}` (`button <= 5`)
  - `{"type":"mouse_wheel","dx":i16,"dy":i16}`
  - `{"type":"key","scancode":u32,"pressed":bool}` (valid XT Set 1 scancodes `0x01..=0xFF` and `0xE001..=0xE07F`; extended `0xE0XX` normalized to `(base & 0x7F) | 0x80`; other values dropped)
  - `{"type":"clipboard","text":"..."}`
  - `{"type":"resize","width":u16,"height":u16}` (VMM display resize requests clamped to `[640..=3840] x [480..=2160]`, even-aligned; encoder session negotiation clamps to `[64..=3840] x [64..=2160]`, even-aligned)
  - `{"type":"select_display","display_id":u8}`
  - `{"type":"stylus","x":i32,"y":i32,"pressure":number,"tilt_x":number,"tilt_y":number,"buttons":u32,"in_range":bool}`
- **`BitrateFeedback` (`0x22`)**:
  ```json
  { "target_kbps": 8000, "dropped_frames": 0, "rtt_us": 250 }
  ```
- **`Ping` (`0x40`) / `Pong` (`0x41`)**:
  ```json
  { "client_ts_us": 1735550000000000, "server_ts_us": 1735550000000220 }
  ```
- **`VramReclaimRequest` (`0x32`) / `VramReclaimAck` (`0x33`)**:
  - Request: `{"context_id":u64,"current_mb":u64,"target_mb":u64,"reclaim_mb":u64,"urgency":u8}`
  - Ack: `{"context_id":u64,"released_mb":u64,"new_current_mb":u64}`
- **`FileTransferStart` (`0x50`) / `End` (`0x52`) / `Cancel` (`0x54`) / `Ack` (`0x53`)**:
  - Start: `{"transfer_id":u32,"rel_path":"...","total_bytes":u64,"delete":bool}`
  - End / Cancel: `{"transfer_id":u32}`
  - Ack: `{"transfer_id":u32,"ok":bool,"message":"...","guest_path":"..."|null}`
  - Path security: `rel_path` **MUST** be valid UTF-8, `1..=1024` bytes, **MUST NOT** start with `/`, **MUST NOT** contain `..` path segments, NUL (`0x00`), backslash (`\`), colon (`:`), or control bytes (`< 0x20`, `0x7F`).
- **`UsbRedirControl` (`0x60`)**:
  ```json
  { "slot": 0, "action": "attach"|"detach"|"ack"|"error", "vendor_id": 1234|null, "product_id": 5678|null, "label": "..."|null }
  ```

---

## 7. Video Bitstream, Zero-Reorder VUI, Rate Control, and Recovery Contract

### 7.1 Mandatory Zero-Reorder Bitstream & SPS VUI Rules

Every compressed H.264 (`codec = 0`) and HEVC (`codec = 1`) stream **MUST** satisfy ALL of the following bitstream invariants:

1. **Annex-B Framing with Inline Parameter Sets**: Every IDR frame **MUST** be prefixed with inline SPS and PPS (and VPS for HEVC) NAL units delimited by Annex-B start codes (`0x00 0x00 0x00 0x01`).
2. **Strictly Zero B-Frames (`IPPP...`)**: Encoders **MUST** configure `B-frames = 0` (`frameIntervalP = 1` / `-bf 0`), zero reorder delay, progressive frame mode, and **`max_num_ref_frames = 1`**.
3. **Mandatory SPS VUI Bitstream Restrictions & BT.709 Colorimetry**: Every H.264 and HEVC Sequence Parameter Set (SPS) **MUST** explicitly emit:
   - `vui_parameters_present_flag = 1`
   - `video_signal_type_present_flag = 1`, `video_format = 5` (Unspecified), `video_full_range_flag = 0` (limited / TV range, matching NVENC ARGB->NV12 & client YUV->BGRA decoders)
   - `colour_description_present_flag = 1`, `colour_primaries = 1` (BT.709), `transfer_characteristics = 1` (BT.709), `matrix_coefficients = 1` (BT.709)
   - `bitstream_restriction_flag = 1`
   - **`max_num_reorder_frames = 0`**
   - **`max_dec_frame_buffering = 1`**
4. **Encoder Backend Parameter Equivalence**:
   - **NVENC 12.1 (`GUID_PRESET_P4` + `NV_ENC_TUNING_INFO_LOW_LATENCY (2)`, LP64 `NV_ENC_CONFIG`, 3584 bytes)**:
     - Preset GUID: `GUID_PRESET_P4` (`LO = 0x4862_df06_90a7_b826`, `HI = 0x8186_a073_6dcd_d2b9`); `tuningInfo = NV_ENC_TUNING_INFO_LOW_LATENCY (2)` (`NV_ENC_INITIALIZE_PARAMS` offset `136`)
     - `gopLength` (offset `20`) = `fps * 3`
     - `frameIntervalP` (offset `24`) = `1`, `frameFieldMode` (offset `32`) = `1`
     - `rcParams`: `rateControlMode = VBR (1)` (offset `44`), `averageBitRate` (offset `60`), `maxBitRate = min(floor(avg * 1.1), 50_000_000)` (offset `64`), `vbvBufferSize` (offset `68`) = `vbvInitialDelay` (offset `72`) = `bitrate_kbps * 250` bits (`0.25 s` VBV), `enableAQ = 1` (offset `76`, bit `3`, Spatial AQ), `zeroReorderDelay = 1` (offset `76`, bit `9`), `targetQuality = 0` (offset `128`), `lowDelayKeyFrameScale = 0` (offset `132`)
     - H.264: `repeatSPSPPS = 1` (offset `168`, bit `12`), `idrPeriod = fps * 3` (offset `176`), `maxNumRefFrames = 1` (offset `228`), `h264VUIParameters` (base offset `240`): `videoSignalTypePresentFlag = 1` (`248`), `videoFormat = 5` (`252`), `videoFullRangeFlag = 0` (`256`), `colourDescriptionPresentFlag = 1` (`260`), `colourPrimaries = 1` (`264`), `transferCharacteristics = 1` (`268`), `colourMatrix = 1` (`272`), `bitstreamRestrictionFlag = 1` (`288`)
     - HEVC: `repeatSPSPPS = 1` (offset `184`, bit `7`), `idrPeriod = fps * 3` (offset `188`), `maxNumRefFramesInDPB = 1` (offset `200`), `hevcVUIParameters` (base offset `232`): `videoSignalTypePresentFlag = 1` (`240`), `videoFormat = 5` (`244`), `videoFullRangeFlag = 0` (`248`), `colourDescriptionPresentFlag = 1` (`252`), `colourPrimaries = 1` (`256`), `transferCharacteristics = 1` (`260`), `colourMatrix = 1` (`264`), `bitstreamRestrictionFlag = 1` (`280`)
   - **VA-API (`h264_vaapi` / `hevc_vaapi`)**: `-rc_mode CBR -bf 0 -refs 1 -async_depth 1 -idr_interval 0 -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -g <fps*2> -b:v <kbps>k -maxrate <min(floor(kbps*1.1),50000)>k -bufsize <kbps/4>k -flush_packets 1` (plus `-low_power 1` on Intel VDENC).
   - **Software (`libx264` / `libx265`)**: `-preset ultrafast -tune zerolatency -bf 0 -refs 1 -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -g <fps*2> -b:v <kbps>k -maxrate <min(floor(kbps*1.1),50000)>k -bufsize <kbps/4>k -flush_packets 1` with `repeat-headers=1:annexb=1` (H.264) or `repeat-headers=1` (HEVC).

> **Rationale / Failure Modes Prevented**: Hardware Vulkan Video H.264 decoders strictly follow ITU-T H.264 Annex E. When a High Profile (`profile_idc = 100`) SPS omits `bitstream_restriction_flag = 1` / `max_num_reorder_frames = 0`, the decoder computes `max_num_reorder_frames = 4..16` from the profile level and buffers frames in a reorder heap. During continuous 60 Hz motion this appears only as extra lag, but during a finite UI animation with no subsequent mouse motion (such as an 11-frame Windows Start Menu close animation), the decoder **traps the final 4–11 frames indefinitely** until mouse movement or the next periodic IDR arrives. Setting `bitstreamRestrictionFlag = 1` + `maxNumRefFrames = 1` guarantees strict **1-packet-in, 1-frame-out** zero-reorder decode.

### 7.2 Mandatory Periodic GOP & Instant IDR Recovery

1. **Prohibition on Infinite GOP**: Hosts **MUST NOT** configure infinite GOP (`0xFFFF_FFFF`). Hosts **MUST** configure a finite periodic IDR safety net of at most **`fps * 3`** frames (`fps * 3`, valid range `[3, 720]` for `fps in 1..=240`, on NVENC; `fps * 2` on VA-API and software fallback encoders).
2. **Instant IDR on Client Drop Feedback**: Upon receiving `MsgType::BitrateFeedback` (`0x22`) with `dropped_frames > 0`:
   - The host **MUST** immediately set an internal `need_idr` flag **AND** immediately wake the TX task.
   - The TX task **MUST** bypass normal frame-interval pacing when `need_idr` is set, encoding and transmitting an IDR keyframe immediately (`< 10 ms`, typically `~3 ms`).
   - The host **MUST** also emit an IDR on frame 0, on resolution change, and on `HPRS` `FORCE_IDR`.

> **Rationale / Failure Modes Prevented**: Infinite GOP combined with ignoring `dropped_frames > 0` creates a permanent display freeze whenever a client loses sync (e.g. decode error or catastrophic backlog): the client enters `waiting_for_idr`, discards all P-frames, and repeatedly sends `BitrateFeedback(dropped_frames > 0)` every 500 ms — which slashes bitrate to the floor while the host never emits an IDR to unfreeze the stream.

### 7.3 VBV Buffer Sizing, AIMD Adaptive Bitrate (ABR), and Hysteresis

- **0.25-Second VBV Buffer & Tight 1.1× Peak Ceiling (NVENC & Fallback Encoders)**:
  ```text
  max_bitrate_kbps(bitrate_kbps) = min(floor(bitrate_kbps * 11 / 10), 50_000)
  vbv_bits(bitrate_kbps, fps)    = bitrate_kbps * 250
  ```
  *(Range `[250_000, 12_500_000]` bits for `bitrate_kbps in 1_000..=50_000`, strictly within `[65_536, 12_500_000]` bits and `UInt32` without overflow; `lowDelayKeyFrameScale = 0`, `targetQuality = 0`.)*

  > **Rationale / Failure Modes Prevented**: (1) Combining `GUID_PRESET_P1` + `NV_ENC_TUNING_ULL` + `lowDelayKeyFrameScale = 1` with a tiny 5-frame VBV (`~83 KB` at 8 Mbps / 60 Hz) forces NVENC to cap IDR keyframes to `1x` P-frame size (`~44 KB` for 1080p), producing severe macroblocking and text blur. (2) Conversely, setting `ABR_BASE_1080P_KBPS = 20_000` with a `2.5×` ABR cap (`50_000 kbps`), a `1.5×` VBR `maxBitRate` (`75 Mbps`), and a `0.5 s` (`25 Mbit`) VBV allows 1080p60 desktop motion to overshoot to `64+ Mbps` on LAN. Using `12_000 kbps` initial / `24_000 kbps` max for 1080p, a tight `1.1×` `maxBitRate` (strictly `<= 50 Mbps`), and `0.25 s` VBV (`375 KB–750 KB` at 1080p) preserves crisp `>200 KB` IDR keyframes and zero-reorder latency while preventing 64 Mbps bursts.

- **Resolution-Scaled AIMD Bitrate Controller**:
  - Absolute bounds: `[1_000, 50_000]` kbps.
  - Initial bitrate: `clamp(round(12_000 * width * height / (1920 * 1080)), 1_000, 50_000)` (anchored at `12_000` kbps for 1080p; `12_000` kbps if either dimension is `0`).
  - Upper cap: `clamp(initial_kbps * 2, 1_000, 50_000)` (`2x` initial, e.g. `24_000` kbps at 1080p, `50_000` kbps at 4K).
  - Client cap: when `BitrateFeedback.target_kbps > 0`, desired bitrate is additionally clamped to `<= clamp(target_kbps, 1_000, max_kbps)`.
  - Congestion predicate: `dropped_frames > 0 || socket_unsent_bytes > 262_144 || rtt_us > 100_000`.
    - If congested: `next = clamp(floor((current * 3 + 2) / 4), 1_000, max_kbps)` (multiplicative 0.75x backoff).
    - Else if `socket_unsent_bytes == 0`: `next = clamp(current + floor(min(elapsed_ms, 60_000) * 250 / 1_000), 1_000, max_kbps)` (additive `+250 kbps/s` ramp).
    - Else (moderate backlog `1..=262_144` bytes): hold `current`.
- **Mandatory 8% Encoder Reconfigure Hysteresis**:
  - Hosts **MUST NOT** call hardware encoder bitrate reconfiguration on every feedback tick. Reconfiguration **MUST** be gated by:
    ```text
    should_reconfigure(applied_kbps, desired_kbps) =
        desired_kbps > 0 && (applied_kbps == 0 || |applied_kbps - desired_kbps| * 100 >= applied_kbps * 8)
    ```
- **Socket Send-Queue Backpressure**:
  - Before encoding a non-keyframe, if kernel `TIOCOUTQ` unsent bytes `> 524_288` (512 KiB), the host **SHOULD** skip that non-keyframe. Keyframes (`is_keyframe == true`) **MUST NEVER** be skipped for backpressure.

---

## 8. Transmission Pacing and Client Decode Pipeline Contract

### 8.1 Host Phase-Locked Microsecond TX Pacing

Let `frame_iv_us = clamp(floor(1_000_000 / fps), 4_166, 1_000_000)` (e.g., `16_666 us` at 60 Hz) and `now_mono_us` be monotonic host time in microseconds.

1. **Frame-Due Rule**: A frame is eligible for immediate encoding if `force_idr` is true, OR:
   ```text
   tx_frame_due(now_mono_us, next_frame_us, frame_iv_us, has_new_frame) =
       (next_frame_us == 0)
    || (now_mono_us >= next_frame_us)
    || (has_new_frame && (next_frame_us - now_mono_us) <= floor(frame_iv_us / 4))
   ```
   *(Grants a 25% early-arrival lead — `4.16 ms` at 60 Hz — when a fresh guest frame has already been published.)*

2. **Phase-Locked Deadline Advancement**: After encoding a frame, `next_frame_us` **MUST** advance without cumulative phase drift:
   ```text
   advance_next_frame_us(prev_next_us, now_mono_us, frame_iv_us) =
       if prev_next_us == 0:
           now_mono_us + frame_iv_us
       else if now_mono_us >= prev_next_us && (now_mono_us - prev_next_us) < frame_iv_us:
           prev_next_us + frame_iv_us          // recover slight lateness, keep phase lock
       else if now_mono_us < prev_next_us && (prev_next_us - now_mono_us) <= floor(frame_iv_us / 4):
           prev_next_us + frame_iv_us          // encoded slightly early, keep exact average FPS
       else:
           now_mono_us + frame_iv_us           // resync after idle gap >= 1 frame
   ```

3. **Wake-Pipe Poll Timeout Rule**:
   ```text
   max_w_ms = 4   if audio_or_usb_active
            = 16  else if event_driven_ctl_active
            = 2   otherwise

   wait_ms = if (encoded_this_tick || has_pending_frame):
                 if cur_us < next_frame_us:
                     clamp(ceil((next_frame_us - cur_us) / 1000), 1, max_w_ms)
                 else:
                     0
             else:
                 max_w_ms
   ```
   Hosts **MUST** poll their event wakeup descriptor with timeout `wait_ms` (never sleeping a flat `16 ms` after draining a wakeup while a guest frame is already pending!).

4. **Idle Keepalive**: When a live display source is connected and `now_ms - last_sent_ms >= 250` ms, the host **SHOULD** emit a keepalive frame so newly attached or idle viewers stay synchronized.

> **Rationale / Failure Modes Prevented**: Without the 25% lead tolerance and pending-frame timeout clamp, a guest frame arriving `2 ms` early wakes and drains the wakeup pipe, fails `now >= next_frame_us`, and then enters a flat `16 ms` sleep with the wakeup pipe already drained — halving smooth 60 FPS animations to `30–45 FPS`.

### 8.2 Client Decode Thread, Queueing, and Zero-Drop-P-Frame Contract

```text
  [TCP/TLS Reader]
         |
         +--> Ping/Pong, CursorShape, Clipboard, USB, Audio --> [Immediate Control/Media Dispatch]
         |
         +--> VideoFrame (0x10) --> [Bounded Channel, capacity >= 64]
                                               |
                                               v
                                   [Dedicated Decoder Thread]
                                     1. Zero-reorder SPS check (and poc_type==2 defense-in-depth patch)
                                     2. Decode ALL compressed P-frames in strict arrival order
                                     3. Parallel SIMD NV12/YUV420 -> BGRA (for W*H > 640*480 && H >= 64)
                                     4. Atomic overwrite of latest decoded BGRA frame slot
                                        (Frame dropping happens ONLY here!)
                                     5. Signal UI wakeup
```

1. **Dedicated Decode Thread**: Clients **MUST** decode video frames on a dedicated thread decoupled from the network reader/writer loop, fed by bounded queue(s) of capacity **`>= 64` frames** (e.g., two chained `>= 64`-frame transport-to-router and router-to-decoder queues).
2. **Prohibition on Dropping Compressed Inter-Frame Packets**: Clients **MUST NOT** drop compressed `H264`, `Hevc`, or `Av1` P-frames due to mild queue depth (e.g., `queue_depth >= 2`). Only intra-only `RawBgra` frames may be dropped pre-decode. Dropping a single compressed P-frame corrupts the decoder reference picture buffer (DPB).
3. **Catastrophic Backlog / Error Recovery**:
   - **Queue Overflow**: Only if a decode queue overflows (`>= 64` frames) may the client enter `waiting_for_idr` and discard subsequent P-frames until the next IDR; upon entering `waiting_for_idr`, the client **MUST** immediately transmit `MsgType::BitrateFeedback` (`0x22`) with `dropped_frames >= 1` (rate-limited to at most once every `150 ms`; subsequent skips during recovery are reported on the normal `500 ms` periodic feedback interval).
   - **Decode Errors**: On decoder error, the client **MUST** immediately transmit `BitrateFeedback(dropped_frames >= 1)` (subject to the same `150 ms` rate limit), and reset/fall back after the consecutive decode-error threshold (`10` for hardware decoders, `15` for software decoders).
4. **Slice-Level Threading Only**: Any software or FFmpeg-backed fallback decoder **MUST** use slice-level threading (`-thread_type slice`), **NEVER** frame-level multi-threading (which introduces N frames of output delay).
5. **Defense-in-Depth Zero-Reorder SPS Patch**: When a hardware decoder receives an H.264 SPS with `pic_order_cnt_type == 2` (which ITU-T H.264 §7.4.2.1.1 guarantees has zero B-frame reordering) where `max_num_reorder_frames != 0` (either VUI `bitstream_restriction_flag` is omitted or `max_num_reorder_frames > 0`), the client **SHOULD** patch the trailing VUI restriction bits to `max_num_reorder_frames = 0, max_dec_frame_buffering = max(existing, max_num_ref_frames, 1)` (with exact RBSP trailing stop bit and `0x00 0x00 0x03` emulation prevention) as a zero-allocation pass-through for compliant hosts.
6. **Warm-Heap Frame Memory**: On Linux/glibc clients whose UI framework frees decoded 8–15 MiB RGBA/BGRA frame buffers on present, the client **SHOULD** configure `mallopt(M_MMAP_THRESHOLD, 16 MiB)` and `mallopt(M_TRIM_THRESHOLD, 32 MiB)` once at startup so 1080p/1440p frame buffers remain in warm `brk` heap memory (eliminating per-frame `mmap`/`munmap` TLB shootdowns and ~2,025 minor page faults per 1080p frame).

---

## 9. Local Hypervisor Capture Protocols (`HFB0`, `HAU0`, and Control NDJSON)

### 9.1 `HFB0` Framebuffer Shared Memory (`/dev/shm/hyperion/<vm_id>.fb`)

`HFB0` v1 is a POSIX `MAP_SHARED` file (mode `0660`, max size `256 MiB`) with a 4096-byte little-endian header page followed by two equal-sized pixel slots (`buffer_count = 2`) and a 64 KiB hardware cursor region:

```text
Offset  Size   Field                   Notes
------  -----  ----------------------  ------------------------------------------------
0x00    4B     magic                   0x48464230 (readers also accept LE ASCII 0x30424648)
0x04    4B     version                 1
0x08    4B     width                   Active width in pixels (1..=7680)
0x0C    4B     height                  Active height in pixels (1..=4320)
0x10    4B     stride                  Active row stride in bytes (>= width * 4, <= 65536)
0x14    4B     pixel_format            1 = BGRA8888, 2 = RGBA8888
0x18    4B     buffer_count            2
0x1C    4B     active_index            0 or 1 (Atomic Release/Acquire)
0x20    8B     frame_seq               Monotonic frame counter (Atomic Release/Acquire)
0x28    8B     buf0_offset             Byte offset of slot 0 (0x1000)
0x30    8B     buf1_offset             Byte offset of slot 1
0x38    8B     slot_size               Bytes allocated per slot
0x40    4B     dirty_x                 Last flush dirty rect X
0x44    4B     dirty_y                 Last flush dirty rect Y
0x48    4B     dirty_w                 Last flush dirty rect width
0x4C    4B     dirty_h                 Last flush dirty rect height
0x50    4B     flags                   Bit 0: DISPLAY_ENABLED (1)
                                       Bit 1: CURSOR_VISIBLE  (2)
                                       Bit 2: SHUTDOWN        (4)
0x54    4B     cursor_seq              Monotonic cursor counter (Atomic Release/Acquire)
0x58    4B     cursor_w                Cursor width (<= 128)
0x5C    4B     cursor_h                Cursor height (<= 128)
0x60    4B     cursor_hot_x            Cursor hotspot X
0x64    4B     cursor_hot_y            Cursor hotspot Y
0x68    8B     cursor_offset           Byte offset of 64 KiB cursor RGBA8888 region
```

- **Strict Writer Publication Order (Lock-Free Double-Buffer Protocol)**:
  1. Select `next_idx = active_index ^ 1`.
  2. Copy updated pixels into slot `next_idx`. To keep both slots 100% bit-exact with minimal memory bandwidth, incremental updates **MUST** copy at least the bounding union **`prev_dirty ∪ cur_dirty`** (falling back to a full-frame copy on the first two frames, dimension/format/scanout change, invalid rect, or when union area `>= 75%`).
  3. Write `width`, `height`, `stride`, `pixel_format`, `dirty_{x,y,w,h}`, and `flags`.
  4. Execute `Release` fence -> store `active_index = next_idx` -> `Release` fence -> store `frame_seq = frame_seq + 1` -> `Release` fence.
  5. Immediately signal the VMM I/O reactor (`eventfd`, `< 50 us`) so `frame_ready` is broadcast without polling delay.
- **Strict Reader Consumption Order**:
  1. Load `flags` (Acquire); if `SHUTDOWN` (`0x04`) is set, treat the mapping as closed and reopen on next tick.
  2. Load `frame_seq` (Acquire). If `frame_seq == 0` or unchanged (and no forced refresh), skip.
  3. Load `active_index` (Acquire), resolve `slot_off` (`buf0_offset` or `buf1_offset`), and verify `slot_off >= 4096 && slot_off + stride * height <= file_len`.
  4. Pass the mapped pointer directly to GPU DMA (`cuMemHostRegister` with `CU_MEMHOSTREGISTER_READ_ONLY | CU_MEMHOSTREGISTER_PORTABLE`, `0x08 | 0x01`) using native `ARGB` (`0x01000000`) for `BGRA` or `ABGR` (`0x10000000`) for `RGBA` (zero CPU channel swizzle).
- **QEMU DMA-BUF Y-Orientation Rule**: When capturing from an OpenGL DMA-BUF surface reporting `y0_top`, `flip_y` **MUST** equal `y0_top` (`src_row = y0_top ? (height - 1 - row) : row`).

### 9.2 `HAU0` Audio Shared Memory (`/dev/shm/hyperion/<vm_id>.audio`)

`HAU0` v1 is a POSIX `MAP_SHARED` file (mode `0660`, default size `0x41000` = `266_240` bytes, max file `16 MiB`, format `1 = PCM_S16LE`) with a 4096-byte header hosting two cache-line-isolated Single-Producer Single-Consumer (SPSC) byte rings (default playback ring at `0x1000` size `0x20000`, default capture ring at `0x21000` size `0x20000`):

| Offset | Size | Field | Ring / Role |
|---:|---:|---|---|
| `0x00` | 4B | `magic` | `0x48415530` (or LE ASCII `0x30554148`) |
| `0x04` | 4B | `version` | `1` |
| `0x08` | 4B | `flags` | Bit `0`: `PLAYBACK_ACTIVE (1)`, Bit `1`: `CAPTURE_ACTIVE (2)`, Bit `2`: `SHUTDOWN (4)` |
| `0x10` / `0x14` | 4B / 4B | `pb_sample_rate` / `pb_channels` | Playback (Guest -> Host) rate & channel count |
| `0x18` / `0x1C` | 4B / 4B | `pb_format` / `pb_period_frames` | Playback format (`1 = PCM_S16LE`) & period frames (default `480`) |
| `0x20` / `0x28` | 8B / 8B | `pb_ring_offset` / `pb_ring_size` | Playback ring bounds (default `0x1000` / `0x20000`, min `4096`) |
| `0x30` / `0x34` | 4B / 4B | `pb_format_gen` / `pb_muted` | Playback format generation counter & mute flag (`0`/`1`) |
| `0x40` / `0x80` | 8B / 8B | `pb_write_pos` / `pb_read_pos` | Monotonic byte cursors (64B cache-line separated) |
| `0xC0` / `0xC4` | 4B / 4B | `cap_sample_rate` / `cap_channels` | Capture (Host -> Guest) rate & channel count |
| `0xC8` / `0xCC` | 4B / 4B | `cap_format` / `cap_period_frames` | Capture format (`1 = PCM_S16LE`) & period frames (default `480`) |
| `0xD0` / `0xD8` | 8B / 8B | `cap_ring_offset` / `cap_ring_size` | Capture ring bounds (default `0x21000` / `0x20000`, min `4096`) |
| `0xE0` | 4B | `cap_format_gen` | Capture format generation counter |
| `0x100` / `0x140` | 8B / 8B | `cap_write_pos` / `cap_read_pos` | Monotonic byte cursors (64B cache-line separated) |

- **Normative `HAU0` Consumer Synchronization, Multi-Viewer SPMC Isolation, Overrun Recovery, Format Refresh, and Mute Rules**:
  1. **Initial Attach Cursor Sync & Per-Session Local Cursor (SPMC-Safe)**: Upon opening and validating a `HAU0` mapping (`O_RDWR | O_NOFOLLOW | O_CLOEXEC`, `pb_ring_size in [4_096, 16_777_216]`, `pb_ring_offset >= 4_096`, `pb_ring_offset + pb_ring_size <= file_len`), the Host **MUST** load `pb_format_gen` (`0x30`, Acquire) and `pb_write_pos` (`0x40`, Acquire), initialize a **per-session local cursor** `local_pb_rpos = pb_write_pos - (pb_write_pos % 4)`, and advance shared SHM `pb_read_pos` (`0x80`, Release) only monotonically (`local_pb_rpos > shm_rpos || shm_rpos > pb_write_pos`). Every subsequent playback read **MUST** track and advance `local_pb_rpos` independently rather than sharing SHM `pb_read_pos` across sessions; otherwise two concurrent viewer sessions (or an overlapping reconnect / `--headless-diag` probe) race on `0x80` and steal alternating PCM slices from each other, causing severe choppy audio distortion.
  2. **Dynamic Format Refresh (`pb_format_gen`)**: Before each playback read, the Host **MUST** load `pb_format_gen` (`0x30`, Acquire). If it differs from the cached generation, the Host **MUST** reload `pb_sample_rate` (`0x10`, accepting `8_000..=192_000` Hz, fallback `48_000`) and `pb_channels` (`0x14`, accepting `1..=8`, fallback `2`) and update its cached generation.
  3. **Cursor Inversion & Ring Overrun Recovery (`hau0_effective_read_pos`)**: On every playback drain, the Host **MUST** load `wpos = pb_write_pos` (Acquire) and compute the bounded effective read cursor from the session's `local_pb_rpos`:
     ```text
     keep = 7_680 if pb_ring_size >= 7_680 else 4_096   // 40 ms @ 48 kHz stereo S16LE

     eff_raw = if rpos > wpos:
                   wpos                                 // cursor inversion / VMM reset
               else if (wpos - rpos) > pb_ring_size:
                   wpos - keep                          // producer lapped consumer (overrun)
               else:
                   rpos

     eff_rpos = eff_raw - (eff_raw % 4)
     ```
     If `eff_rpos != rpos`, the Host **MUST** immediately store `pb_read_pos = eff_rpos` (`Release`) before reading from `(eff_rpos % pb_ring_size)`.
  4. **Muted Playback Silent Drain (`pb_muted`)**: After computing the clamped chunk length `n > 0`, the Host **MUST** load `pb_muted` (`0x34`, Acquire). When `pb_muted != 0`, the Host **MUST** advance `pb_read_pos = eff_rpos + n` (`Release`) to silently drain the ring (preventing backlog buildup and spurious overrun on unmute) and emit **no** `AudioPacket` (`0x11`).
  5. **Frame Alignment & Chunk Caps**: Every SPSC read/write chunk **MUST** be aligned down to a 4-byte stereo 16-bit frame boundary (`len - (len % 4)`). The Host **MUST** cap each SPSC drain/write step to **`<= 32_768` bytes** (`HAU0_MAX_CHUNK_BYTES`), and live viewer TX loops **SHOULD** drain outbound playback `AudioPacket` (`0x11`) chunks with a per-tick cap of **`16_384` bytes** (`16 KiB`).

> **Rationale / Failure Modes Prevented**: When a VM runs audio-producing software (e.g., 3D games) before a viewer attaches or across temporary stalls, `pb_write_pos` advances megabytes past `pb_read_pos` (`wpos - rpos >> 128 KiB`). Clamping `avail = min(wpos - rpos, ring_size)` without snapping `pb_read_pos` leaves the consumer permanently lapped behind the producer, reading overwritten wrap-around and concurrently mutated ring bytes — heard by the user as loud continuous static/noise. Snapping `pb_read_pos = wpos` on attach, snapping to `wpos - 7_680` (40 ms) on overrun, silently draining when muted, and using a `16 KiB` (~85.3 ms) outbound chunk cap eliminate lapped static permanently.

### 9.3 HyperionCtl AF_UNIX NDJSON Protocol (`/run/hyperion/<vm_id>.ctl`)

- Framing: Newline-delimited UTF-8 JSON (`\n`-terminated lines) over `AF_UNIX SOCK_STREAM`.
- **Greeting (`VMM -> Host` on connect)**:
  - `{"protocol":"hyperionctl/1.0","event":"HELLO","data":{"version":"0.2.0","vm_id":"<vm_id>"},"ts":<ms>}\n`
  - Clients awaiting a request reply **MUST** skip asynchronous event lines lacking an `"id"` field (such as `HELLO` or `frame_ready`).
- **Response Envelope (`VMM -> Host`)**:
  - Success: `{"protocol":"hyperionctl/1.0","id":"<id>","ok":true,"result":{...}}\n`
  - Error: `{"protocol":"hyperionctl/1.0","id":"<id>","ok":false,"error":"<message>"}\n`
- **Requests (`Host -> VMM`)**:
  - `{"id":"fb-1","op":"vm.framebuffer_info"}\n` -> `result`: `enabled`, `shm_path`, `width`, `height`, `stride`, `format`, `dirty_seq`.
  - `{"id":"au-2","op":"vm.audio_info"}\n` -> `result`: `enabled`, `shm_path`, plus `playback` and `capture` objects (omitted when `enabled == false`).
  - `{"id":"rs-3","op":"vm.set_display_size","width":W,"height":H}\n` (VMM accepts `W in [64..=7680]`, `H in [64..=4320]`, rounded down to even; Host viewer resize requests clamp to `W in [640..=3840]`, `H in [480..=2160]`, even).
  - `{"id":"in-4","op":"vm.inject_input","kind":..., ...}\n`:
    - `kind="key"`: `"scancode":u32, "pressed":bool`
    - `kind="mouse_move"`: `"x":i32, "y":i32, "absolute":bool, "abs_x":u32, "abs_y":u32` (for absolute motion, `abs = 0` if `dim <= 1`, else `floor(clamp(coord, 0, dim - 1) * 32767 / (dim - 1))`; `"abs_x"`/`"abs_y"` are included when `absolute == true`)
    - `kind="mouse_button"`: `"button":u8, "pressed":bool`
    - `kind="mouse_wheel"`: `"dx":i16, "dy":i16`
- **Events (`VMM -> Host`)**:
  - `{"protocol":"hyperionctl/1.0","event":"frame_ready","data":{"seq":N},"ts":<ms>}\n` — marked droppable by the VMM if a slow peer's send buffer is full (`POLLOUT == 0`).
- **Normative Non-Blocking Rules**:
  1. The Host **MUST** send `vm.inject_input` lines non-blockingly (`poll(POLLOUT, 0)` + `MSG_DONTWAIT`; if temporarily full before byte 0, drop cleanly without blocking RX/Ping or tearing the socket).
  2. Any drain of incoming `.ctl` bytes performed around input forwarding **MUST** scan for `"frame_ready"` and latch a pending wakeup flag so `frame_ready` notifications are **NEVER** silently discarded during mouse movement.
  3. The Host **SHOULD** burst-coalesce consecutive same-mode `mouse_move` events (clamping accumulated relative deltas to `[-32_767, 32_767]`) and flush immediately before any button, key, wheel, resize, or non-input frame.
  4. The VMM **MUST** execute all blocking virtual disk syscalls (`pread`, `pwrite`, `fdatasync`, `fsync` on both VirtIO-Blk and AHCI) **OUTSIDE** the global VM execution lock so guest disk flushes never freeze vCPUs, display publication, or `frame_ready` delivery.

---

## 10. Client Pointer Visibility State Machine

Some guest display drivers (e.g., Wayland / Linux KMS with VirtIO-GPU hardware cursor) emit `CursorShape` (`0x12`) bitmaps separately from the framebuffer, while others (e.g., Windows `viogpudo.sys`) composite the guest pointer directly into the `HFB0` framebuffer without emitting `CursorShape` packets.

To prevent both **invisible cursors** (over UI chrome) and **double cursors** (host OS cursor drawn on top of a framebuffer-composited guest cursor), viewers **MUST** implement the following deterministic state machine and apply the resulting host cursor visibility on **both** pointer-motion events and every frame render pass:

| Priority | Condition | Hide Host OS Cursor | Show DOM Overlay Cursor | Use Host Default Arrow | Enable Native Custom Cursor |
|---:|---|---|---|---|---|
| 1 | `over_ui \|\| !connected \|\| session_finished` | `false` | `false` | `true` | `false` |
| 2 | `relative_mouse_grab` | `true` | `false` | `false` | `false` |
| 3 | `native_custom_cursor && remote_cursor_visible` | `false` | `false` | `false` | `true` |
| 4 | Connected over VM canvas (default, incl. Windows framebuffer cursor) | **`true`** | `remote_cursor_visible && has_dom_cursor_image` | **`false`** | `false` |

> **Rationale / Failure Modes Prevented**: Leaving the host OS cursor visible whenever no `CursorShape` bitmap has been received produces a permanent double mouse cursor on Windows guests because Windows draws its pointer directly into the video stream. Rule 4 hides the host OS cursor cleanly over the active VM canvas while Rule 1 restores the host arrow whenever the pointer enters the top bar, dialogs, or disconnected state.

---

## 11. Zero-Copy GPU Swapchain Present Protocol (`HPRS` v1)

`HPRS` v1 transfers rendered 3D swapchain images directly from the GPU Execution Peer to the Streaming Host's hardware video encoder with zero CPU readback.

- **Transport**: `AF_UNIX SOCK_SEQPACKET` at `/run/helios/present.sock`.
- **Peer Authentication**: Server **MUST** verify peer credentials via `SO_PEERCRED` and accept only peers where `peer_uid == 0 || peer_uid == geteuid()`.
- **FD Passing**: Exported Vulkan external memory FDs (`VK_KHR_external_memory_fd`, optionally `VK_EXT_external_memory_dma_buf` and `VkMemoryDedicatedAllocateInfo`) and optional sync FDs are attached via `SCM_RIGHTS` ancillary control messages (8-byte `cmsg` alignment, bounded to `<= 8` control headers).
- **Magic**: Bytes `0..4` of every message **MUST** be ASCII `"HPRS"` (`0x48, 0x50, 0x52, 0x53`; `0x53525048` LE).
- **Desktop Arbiter Lease**: Active `HPRS` presentation overrides desktop `HFB0` capture for the matching `vm_id`, guarded by a `10_000 ms` crash-only watchdog lease — EXCEPT for the reserved persistent desktop scanout surface (`surface_id == 0xFFFF_0001` with `PRESENT_FLAG_PERSISTENT_DESKTOP (0x0020)`), which holds a non-expiring lease (`expires_ms = u64::MAX`) until explicit `PRESENT_FLAG_DEMOTE_DESKTOP (0x0010)`, `UnregisterSurface`, or peer disconnect.
- **Swapchain Re-Registration Generation**: The Host assigns a monotonically incrementing `reg_generation: u64` on every `RegisterSwapchainImage` (closing any superseded FD), and viewer encoders **MUST** key imported CUDA/NVENC external memory caches by `(surface_id, image_index, dmabuf_fd, reg_generation)` so kernel FD reuse after swapchain resize never aliases stale GPU memory.

### 11.1 `HPRS` Message Types and Flags

| `msg_type` (`u16 LE`) | Name | Wire Size | Ancillary FD | Flags (`u16 LE` at offset 6) |
|---:|---|---:|---|---|
| `1` | `RegisterSwapchainImage` | `168 B` (`152 B` legacy) | Memory FD | `1=OPAQUE_FD`, `2=HAS_TIMELINE_SEM`, `4=MULTI_PLANE`, `8=HAS_DEVICE_UUID` |
| `2` | `PresentSlot` | `64 B` | Optional sync FD | `1=FORCE_IDR`, `2=RESIZE_PENDING`, `4=HAS_SYNC_FD`, `8=HDR10`, `16=DEMOTE_DESKTOP`, `32=PERSISTENT_DESKTOP` |
| `3` | `PresentAck` | `48 B` | None | Field at offset 6 is `status`: `0=OK`, `1=FALLBACK_STAGING`, `2=SURFACE_NOT_FOUND` |
| `4` | `UnregisterSurface` | `24 B` | None | Reserved (`0`) |
| `5` | `SetCursor` | `32 B` + RGBA (`<= 64 KiB`) | None | `1=CURSOR_VISIBLE` |

### 11.2 `RegisterSwapchainImage` (`168` Bytes, `msg_type = 1`)

```text
Offset  Size   Type        Field               Normative Rules
------  -----  ----------  ------------------  -----------------------------------------
0       4B     [u8; 4]     magic               "HPRS" (0x48, 0x50, 0x52, 0x53)
4       2B     u16 LE      msg_type            1
6       2B     u16 LE      flags               REG_FLAG_* bitmask
8       8B     u64 LE      vm_id_hash          64-bit hash of vm_id
16      64B    [u8; 64]    vm_id               NUL-padded UTF-8 VM identifier
80      8B     u64 LE      surface_id          Unique swapchain surface ID
88      4B     u32 LE      image_index         Swapchain slot index (< 16)
92      4B     u32 LE      width               1..=16_384
96      4B     u32 LE      height              1..=16_384
100     4B     i32 LE      vk_format           37..=43 -> RGBA/ABGR; else BGRA/ARGB
104     4B     u32 LE      drm_fourcc          XR24 / XB24 / AB30 / AB4H
108     4B     u32 LE      _pad_fourcc         0
112     8B     u64 LE      drm_modifier        DRM format modifier
120     4B     u32 LE      stride              Primary plane row pitch in bytes
124     1B     u8          plane_count         Plane count (1 for single-plane)
125     3B     [u8; 3]     _pad_stride         0
128     8B     u64 LE      offset              Byte offset (< allocation_size)
136     8B     u64 LE      allocation_size     >= offset + width * height * 4
144     4B     u32 LE      memory_type_index   Vulkan memory type index
148     4B     u32 LE      gpu_index           Host GPU ordinal
152     16B    [u8; 16]    device_uuid         Valid iff (flags & 8) != 0 (required >= 168B when set; 152B legacy accepted when clear; senders MAY always emit 168B zero-padded)
```

*(When `REG_FLAG_MULTI_PLANE (4)` is set, `plane_count - 1` trailing 16-byte `ExtraPlaneLayout` records `{ offset: u64 LE, stride: u32 LE, _pad: u32 LE }` follow immediately.)*

### 11.3 `PresentSlot` (`64` Bytes, `msg_type = 2`)

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      "HPRS" (0x53525048)                      |  0..3
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|        msg_type = 2           |            flags              |  4..7
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       vm_id_hash (u64 LE)                     |  8..15
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       surface_id (u64 LE)                     | 16..23
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|       image_index (u32 LE)    |        reserved (u32 LE)      | 24..31
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                  wait_timeline_value (u64 LE)                 | 32..39
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                 signal_timeline_value (u64 LE)                | 40..47
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       present_id (u64 LE)                     | 48..55
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                    guest_submit_ns (u64 LE)                   | 56..63
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

### 11.4 `PresentAck` (`48` B, `msg_type = 3`), `UnregisterSurface` (`24` B, `msg_type = 4`), & `SetCursor` (`32` B + RGBA, `msg_type = 5`)

- **`PresentAck` (`48 B`)**: `[0..4]` `"HPRS"`, `[4..6]` `msg_type = 3`, `[6..8]` `status` (`0/1/2`), `[8..16]` `surface_id`, `[16..20]` `image_index`, `[20..24]` `encoder_queue_depth`, `[24..32]` `present_id`, `[32..40]` `encode_complete_ns`, `[40..44]` `target_refresh_mhz`, `[44..48]` `reserved` (bit `0` = `CLIENT_VRR`).
- **`UnregisterSurface` (`24 B`)**: `[0..4]` `"HPRS"`, `[4..6]` `msg_type = 4`, `[6..8]` `flags = 0`, `[8..16]` `vm_id_hash`, `[16..24]` `surface_id`.
- **`SetCursor` (`32 B` header + `width * height * 4` RGBA8888, max `65_568 B`)**:
  - `[0..4]` `"HPRS"`, `[4..6]` `msg_type = 5`, `[6..8]` `flags` (`bit 0 = CURSOR_VISIBLE`), `[8..16]` `vm_id_hash`, `[16..24]` `surface_id`, `[24..26]` `width (u16 LE, <= 128)`, `[26..28]` `height (u16 LE, <= 128)`, `[28..30]` `hotspot_x (u16 LE)`, `[30..32]` `hotspot_y (u16 LE)`, `[32..]` `width * height * 4` RGBA8888 bytes (`<= 65_536 B`).
  - `SOCK_SEQPACKET` receivers **MUST** size their receive buffer to at least `65_568` bytes so maximum-sized `128x128` cursor packets are never silently truncated.

### 11.5 Present Modes (`DirectZeroCopy` vs SHM Blit) and Arbiter Transitions

GPU Execution Peers and Streaming Hosts coordinate across three presentation modes:

| Present Mode | Capture Path | CPU Pixel Copies | Typical Use |
|---|---|---:|---|
| **`DirectZeroCopy`** | `HPRS` `RegisterSwapchainImage` (`SCM_RIGHTS` FD) + `PresentSlot` -> GPU encoder directly | **0** | Fullscreen/borderless 3D apps, headless Vulkan surfaces, Wayland compositor-on-Helios |
| **`ReadbackShm`** (SHM blit) | Guest compositor / readback -> `HFB0` shared memory -> Host encoder | 1 (guest/SHM) | Windowed 3D apps composited into the desktop |
| **`HybridPresent`** *(Default)* | Starts in `ReadbackShm`; auto-promotes to `DirectZeroCopy` on fullscreen and auto-demotes on Alt-Tab / un-fullscreen | 0 fullscreen / 1 windowed | Desktop VMs (Linux & Windows) |

Normative transition and fallback rules:
1. **Zero-Copy External Memory Import**: On NVIDIA (`0x10DE`), the Host imports the `RegisterSwapchainImage` FD via `cuImportExternalMemory` (`OPAQUE_FD`, falling back to `CUDA_EXT_MEM_DEDICATED`), maps linear (`cuExternalMemoryGetMappedBuffer`) or tiled (`cuExternalMemoryGetMappedMipmappedArray` -> `cuMipmappedArrayGetLevel(0)`) memory, and registers it directly with NVENC (`nvEncRegisterResource`). On AMD/Intel, the Host imports DMA-BUF FDs via VA-API.
2. **Promotion (`ReadbackShm` -> `DirectZeroCopy`)**: On receiving a `PresentSlot` without `PRESENT_FLAG_DEMOTE_DESKTOP (0x0010)`, the Host acquires/renews the `HPRS` desktop arbiter lease for `vm_id` (`10_000 ms` for transient fullscreen apps; non-expiring `u64::MAX` when `surface_id == 0xFFFF_0001 && (flags & 32) != 0`), suspends `HFB0` capture for that VM, wakes all active TCP and TLS viewer loops for `vm_id`, and returns `PresentAck(status = 0 OK)`.
3. **Demotion & Forced IDR (`DirectZeroCopy` -> `ReadbackShm`)**: On `PRESENT_FLAG_DEMOTE_DESKTOP (0x0010)`, `UnregisterSurface`, peer disconnect, or `10_000 ms` non-persistent lease expiry, the Host **MUST** immediately release the `HPRS` lease, resume `HFB0` desktop capture, and **force an IDR keyframe** (`need_idr = true`) on the first resumed desktop frame so viewers transition with zero visual glitch.
4. **Incompatible Encoder / Import Fallback**: If the active viewer session is running a non-zero-copy encoder (e.g., software fallback) or external-memory import fails, the Host **MUST** fall back cleanly to `HFB0` capture / `PresentAck(status = 1 FALLBACK_STAGING)` rather than stalling the stream.
5. **Thumbnail Readback & Privacy Interaction**: While an `HPRS` `DirectZeroCopy` surface is active for a `vm_id` (and the caller has not pinned an explicit `HFB0` `shm_path`), `/vm/:id/thumbnail` **SHOULD** read back the live `HPRS` linear external-memory surface via CUDA (`cuImportExternalMemory` + `cuMemcpyDtoH_v2`) so thumbnails reflect live WDDM/Helios scanout rather than stale UEFI GOP `HFB0` frames, and **MUST** treat guest window geometry as unavailable, returning `X-Infinibay-Privacy-Applied: full_fallback` with crisp unblurred pixels (never full-screen blur; see Section 13.1).

---

## 12. Multi-Vendor GPU Discovery, Staging Tiers, and Elastic VRAM Budgeting

Conforming hosts **MUST NOT** assume a single GPU vendor:

1. **Dynamic Loading Only**: Hosts **MUST** dynamically load `libvulkan.so.1`, `libcuda.so.1`, `libnvidia-encode.so.1`, `libva.so.2`, and `libEGL.so.1` at runtime (zero hard link-time `DT_NEEDED` dependency on vendor GPU libraries).
2. **Vulkan-First Hardware Enumeration**: Hosts **SHOULD** discover GPUs via Vulkan 1.1+ (`VK_EXT_pci_bus_info`) matched to Linux `/dev/dri/renderD*` nodes, filtering out software rasterizers (`VkPhysicalDeviceType == CPU (4)`), with DRM sysfs fallback classifying `< 2048 MiB` VRAM as Integrated (`1`) and `>= 2048 MiB` as Discrete (`2`).
3. **Strict Vendor Encoder Routing**:
   - PCI Vendor `0x10DE` (NVIDIA): NVENC + CUDA DMA.
   - PCI Vendor `0x1002` (AMD RADV/VCN) and `0x8086` (Intel ANV/`i915`/`xe`/`iHD`): VA-API -> Software fallback.
   - On hybrid multi-GPU hosts, non-NVIDIA GPUs **MUST NOT** invoke NVENC.
4. **DMA-BUF Staging Memory Tier Priority**: When selecting Vulkan host-visible staging memory, implementations **MUST** rank compatible memory types in strict descending order:
   - **Tier 3 (`0x0E`)**: `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`
   - **Tier 2 (`0x0A`)**: `HOST_VISIBLE | HOST_CACHED` (essential on Intel non-LLC iGPUs; 10–30x faster than WC)
   - **Tier 1 (`0x06`)**: `HOST_VISIBLE | HOST_COHERENT` (uncached write-combining fallback)
5. **Elastic VRAM Budgeting & Scheduling**:
   - Default host reserve: `1024 MiB`; default VM lease: `min = 2048 MiB`, `max = 8192 MiB`, floor `64 MiB`; default concurrency limit: `8` VMs per GPU (configurable up to `128` per GPU; `128` global concurrent TCP/TLS connections).
   - Device scheduling rank priority (`VkPhysicalDeviceType` enum -> scheduling rank): `Discrete [type=2, rank=0] < Integrated [type=1, rank=1] < Virtual [type=3, rank=2] < Other [type=0, rank=3] < CPU [type=4, rank=4]`.

---

## 13. Control Plane HTTP/1.1 Interface

The Host exposes an HTTP/1.1 control plane (default TCP `127.0.0.1:9444`).

- **Strict Framing Caps**: Maximum `64` headers (`431` on overflow), maximum `8192` bytes per request/header line (`431`), maximum `262_144`-byte (256 KiB) request body (`413`).
- **Authorization**: `GET /health` is public. All other endpoints **MUST** require either a loopback peer address (`127.0.0.0/8`, `::1`, or `::ffff:127.0.0.1`) OR a constant-time exact match on header `X-InfiniGPU-Secret` (returning `403 Forbidden` otherwise).

| Method | Endpoint | Request / Response Contract |
|---|---|---|
| `GET` | `/health` | `200 OK` JSON: `status`, `gpus` (count), `active_sessions` (count), `host_vram_reserve_mb`, `total_vram_usable_mb`, `total_vram_reserved_min_mb`, `total_vram_allocated_current_mb`, `total_vram_burst_free_mb` |
| `GET` | `/telemetry` | `200 OK` JSON: `gpus` (array), `active_sessions` (array), `encoder_stats`, `attached_bridges` (array), `helios_present` |
| `GET` | `/diag/gpu-caps` | Zero-PII `200 OK` JSON: `status`, `proto_ver`, `version`, `gpu_count`, `nvenc_available`, `vaapi_available`, `vulkan_available`, `tls_enabled`, `hprs_listening`, `active_sessions`, `attached_bridges`, `total_vram_usable_mb`, `total_vram_allocated_mb` |
| `POST` | `/diag/active-probe` | Strictly non-destructive isolated invariant check on synthetic `__diag_ephemeral__` (verifies `0 MiB` VRAM reserve/release invariant, zero-reorder GOP/VBV math, `HAU0` 4-byte alignment, even-dimension clamping, and `HPRS` socket presence; **MUST NEVER** touch live VMs). Returns `200 OK` JSON: `ok`, `encoder_backend`, `zero_reorder_ok`, `hprs_socket_ok`, `audio_align_ok`, `input_clamp_ok`, `viewer_vram_zero_ok`, `duration_ms`. |
| `GET` / `POST` | `/vm/:id/debug-trace` | Bounded Zero-PII per-VM trace ring (`256` entries max per VM, `64` VMs max, TTL clamped `60..=7_200 s`, default `1_800 s`; entries `{ts_ms, category, code, detail_code}` — **MUST NEVER** store tickets, tokens, UUIDs, or PII). `POST` `{"enabled"?: bool, "ttl_sec"?: u32}` -> `{vm_id_registered, enabled, ttl_sec, remaining_sec, entries_count}`. `GET` -> `{enabled, remaining_sec, entries}`. |
| `GET` / `POST` | `/vm/:id/thumbnail` | Optional JSON `{"width", "height", "privacy_mode": "windows"\|"full"\|"none", "shm_path", "windows": {"screen_width", "screen_height", "reliable", "rects": [{"x", "y", "width", "height", "kind": "app"\|"dock"\|"desktop"\|"unknown", "icon_id"?}], "icons": {"<icon_id>": "<base64 PNG>"}}}` (default `640x360` aspect-fitted within `160..=1280`; default `privacy_mode = "windows"`). Returns `200 OK` `image/png` with `X-Infinibay-Frame-Seq`, `X-Infinibay-Privacy-Applied` (`windows`\|`full_fallback`\|`none`), `Cache-Control: no-store` (`404` if no frame). See Section 13.1 for full normative privacy rules. |
| `POST` | `/vm/:id/attach` | JSON `{"rfb_addr": "hyperion:<path>" \| "dbus:<path>" \| "<host:port>", "width", "height", "render_node"?, "gpu_index"?}` -> `200 OK` `{"status":"attached", ...}`. SSRF allowlist: `hyperion:` under `/run/hyperion/`, `/tmp/`, or `/var/lib/infinibay/`; `dbus:` under `/tmp/infinigpu-dbus/` or `/run/infinigpu-dbus/`; TCP strictly loopback or RFC1918 (`10/8`, `172.16/12`, `192.168/16`). |
| `DELETE` | `/vm/:id/attach` | `200 OK` `{"status":"detached", "vm_id", "was_attached"}` |
| `POST` | `/vm/:id/vram-policy` | JSON `{"vram_min_mb", "vram_max_mb"}` -> `200 OK` `{"status":"updated", "updated_leases", ...}` |

### 13.1 Desktop Preview Thumbnail and Privacy Contract

1. **Prohibition on Full-Screen Blur**: Hosts **MUST NOT** apply full-screen blur under any `privacy_mode` (`"windows"`, `"full"`, or `"none"`). Both `"full"` and `"none"` return crisp unblurred PNG frames with `X-Infinibay-Privacy-Applied: none`.
2. **Harbor Blue Privacy Window Cards + Centered PNG Icons (`privacy_mode = "windows"`)**:
   - When `hprs_active == false` and HyperBus `window_geometry` is present with `reliable == true`, `screen_width > 0`, and `screen_height > 0`, the Host **MUST** render occluded `"app"` and `"unknown"` rectangles back-to-front (capped at `MAX_PRIVACY_RECTS = 128`) as Harbor frosted blue rounded cards while preserving `"desktop"` and `"dock"` pixels crisp via a dock exclusion mask.
   - Card fill color **MUST** be derived solely from the Harbor base RGB `(17, 27, 46)` (`86%`) blended with the single mean RGB (`14%`) of the occluded rectangle so mathematically **zero spatial pixel detail** leaks from masked windows.
   - Matching base64-encoded PNG app icons (`MAX_PRIVACY_ICONS = 16`, `<= 16_384` base64 bytes, `<= 262_144` inflated IDAT bytes, `1..=128` px dimensions) are decoded and composited centered inside a rounded badge (`36..=56 px`, icon `20..=32 px`); cards without a matching icon render three subtle placeholder bars. Response header **MUST** be `X-Infinibay-Privacy-Applied: windows`.
3. **Crisp Geometry-Unavailable Fallback**: Whenever an active `HPRS` `DirectZeroCopy` lease owns the VM display, `windows` is omitted, `reliable == false`, or screen dimensions are zero, pixels **MUST** remain crisp and unblurred while the Host returns `X-Infinibay-Privacy-Applied: full_fallback` so callers refresh quickly once reliable geometry arrives.

### 13.2 Sidecar Namespace Lifecycle and `daemon-meta.json` Heartbeat

- **Sidecar Namespace Isolation & Orphan Hazard**: In containerized deployments, the Streaming Host **SHOULD** share the orchestrator's isolated PID and network namespaces (e.g., `pid: "service:backend"`, `network_mode: "service:backend"`, never the host PID namespace) so local `SO_PEERCRED` Unix sockets and shared-memory volumes remain accessible without restarting running VMs during streaming host upgrades. However, recreating or restarting the parent container destroys its network and PID namespaces and orphans any surviving sidecar in the old dead namespace, causing new viewer connections to fail with opaque TCP resets (`ECONNRESET` / `os error 104`) or unreachable control endpoints. Orchestrators recreating the parent container **MUST** recreate dependent GPU sidecars (`infinigpu-host`, `helios-host`).
- **Atomic `daemon-meta.json` Heartbeat**: Sidecar hosts **MUST** periodically (every `10_000 ms`) write a Zero-PII JSON heartbeat file to `/run/infinigpu-dbus/daemon-meta.json` (overridable via `INFINIGPU_DAEMON_META_PATH`) using atomic write-and-rename (`<path>.tmp` -> `rename`) containing:
  ```json
  {
    "daemon": "infinigpu-host",
    "proto_ver": 1,
    "version": "<host-version>",
    "netns_inode": 4026532200,
    "pidns_inode": 4026532199,
    "fd_count": 18,
    "gpus": 1,
    "nvenc": true,
    "vaapi": false,
    "tls_enabled": true,
    "ts_unix": 1767123456
  }
  ```
  where `netns_inode` and `pidns_inode` are parsed from `/proc/self/ns/net` and `/proc/self/ns/pid`, and `fd_count` counts entries in `/proc/self/fd`. Orchestrators and diagnostic collectors **SHOULD** compare `daemon-meta.json`'s `netns_inode` and `pidns_inode` against the parent container's namespace inodes to detect orphaned sidecars immediately.

### 13.3 Client Headless Diagnostic Probe (`--headless-diag`) and Capability Snapshot (`--diag-snapshot`)

Conforming viewer clients / client-core binaries **SHOULD** implement two Zero-PII diagnostic modes for automated troubleshooting and protocol verification:

1. **`--headless-diag` Live Wire Probe**:
   - **Parameters & Bounds**: `--host <addr>` (default `127.0.0.1`), `--port <1..=65535>` (default `9443`), `--vm <id>`, `--ticket <tok>`, `--frames <1..=120>` (default `10`), `--timeout-ms <500..=30000>` (default `5000`), `--tls`, `--insecure-plaintext`, `--tls-insecure-skip-verify`, `--probe-input`, `--usb-probe`, `--usb-slot <0..=3>` (default `3`, keeping user slots `0..=2` untouched), `--audio-probe`, `--audio-window-ms <200..=5000>` (default `900`). Non-loopback hosts **MUST** enforce fail-closed TLS unless `--insecure-plaintext` is explicitly supplied.
   - **Synthetic Mock Virtual USB 2.0 Self-Test (`--usb-probe`)**: After `AuthAck(ok=true)`, sends `UsbRedirControl(Attach)` on `--usb-slot`, exchanges `usbredir` 0.7 binary `usb_redir_hello` + `interface_info` + `ep_info` + `device_connect` over `UsbRedirData`, answers host `GET_DESCRIPTOR` control packets for up to `500 ms` with valid USB 2.0 Device/Config/String descriptors, and tears down cleanly via `usb_redir_device_disconnect` + `UsbRedirControl(Detach)`. USB failures classify into closed-vocabulary Zero-PII enums without failing the video/audio probe.
   - **Zero-PII Streaming Audio Integrity & Playout Probe (`--audio-probe`, `--audio-window-ms`)**: Decodes all received `AudioPacket` (`0x11`) frames in-memory and discards raw samples immediately (**NEVER** buffers, logs, or exports PCM/Opus audio samples). When `--audio-probe` is enabled and `audio_packets > 0`, extends media collection up to `--audio-window-ms` (clamped to `[200, 5000]` ms and bounded by `--timeout-ms`). Validates PCM S16LE channel alignment (`byte_len % (channels * 2) == 0`), `timestamp_us` monotonicity, inter-packet gaps, real-time `AudioPlayoutController` DAC simulation (`underrun_count`, `overrun_trim_count`), streaming RMS dBFS, estimated dominant frequency via positive-going L-channel zero crossings, and packet-boundary vs. intra-packet sample-step discontinuities (catching SPMC multi-viewer 4 ms slice stealing). Audio health never fails the video/auth `exit_code`. The offline `--self-test` mode additionally runs a deterministic synthetic 440 Hz stereo S16LE loopback verification plus an alternating 4 ms slice-drop fault-injection check (`audio=ok`).
   - **Deterministic Exit Codes**:
     - `0` (`"ok"`): `auth_ok == true` AND `frames_received >= 1` AND `idr_frames >= 1`.
     - `1` (`"warn"`): `auth_ok == true` AND (`frames_received == 0` OR `idr_frames == 0`).
     - `2` (`"fail"`): connect/TLS failure, unexpected reset/EOF, or non-version `AuthAck(ok=false)`.
     - `3` (`"version_mismatch"`): server `FrameHeader.version != 1` (`UnsupportedVersion(server_ver)`) OR `AuthAck(ok=false)` error classified as `version_mismatch`.
   - **Zero-PII Output Contract**: Emits a single JSON object to stdout containing `status`, `exit_code`, `client_version`, `protocol_version_client`, `protocol_version_server`, `tls_used`, `connect_ms`, `auth_ms`, `auth_ok`, `auth_error_code`, `gpu_name` (printable ASCII `<= 64 B`), `codec`, `width`, `height`, `negotiated_fps`, `ping_rtt_ms`, `frames_received`, `idr_frames`, `has_sps_pps`, `first_frame_ms`, `min_encode_us`, `max_encode_us`, `avg_encode_us`, `measured_fps`, `audio_probe_enabled`, `audio_packets`, `audio_bytes_total`, `audio_samples_total`, `audio_codec` (`"pcm_s16le"|"opus"|"none"`), `audio_sample_rate`, `audio_channels`, `audio_decode_errors`, `audio_alignment_errors`, `audio_format_changes`, `audio_ts_regressions`, `audio_gap_events`, `audio_max_gap_ms`, `audio_discontinuity_events`, `audio_boundary_max_step`, `audio_intra_max_step`, `audio_clipped_samples`, `audio_rms_dbfs`, `audio_silence_only`, `audio_est_freq_hz`, `audio_playout_underruns`, `audio_playout_overruns`, `audio_health_status` (`"ok"|"idle_silence"|"degraded"|"corrupt"`), `cursor_updates`, `input_probe_sent`, `usb_probe_attempted`, `usb_slot`, `usb_attach_ok`, `usb_attach_error` (`"none"|"socket_missing"|"slot_busy"|"attach_rejected"|"timeout"`), `usb_hello_ok`, `usb_descriptor_ok`, `usb_rtt_ms`, `usb_detach_ok`, `usb_failure_stage` (`"skipped"|"ok"|"socket_missing"|"attach_rejected"|"status_timeout"|"hello_timeout"|"detach_failed"`), and `elapsed_ms`. `auth_error_code`, `usb_attach_error`, `usb_failure_stage`, and `audio_health_status` **MUST** map to closed vocabularies and **MUST NEVER** echo raw server error text, socket paths, audio samples, tickets, VM IDs, or hostnames.
2. **`--diag-snapshot` Offline Capability Snapshot**:
   - Emits a Zero-PII JSON object (`client_type`, `client_version`, `protocol_version`, `decoder_backend`, `hwdec_active`, `cuvid_pipe_enabled`, `pacer_wired`, `trapped_frames`, `p_frame_drops`, `audio_stereo_aligned`, `abi_version_hex`, `self_test_ok`) to stdout and exits `0` when `self_test_ok == true`, else `1`.

---

## 14. Security Considerations

1. **Fail-Closed Pre-Auth**: Reject oversized (`> 16 KiB`), malformed, or non-`AuthHello` initial frames before allocating state.
2. **Constant-Time Authentication & Replay Prevention**: Constant-time HMAC-SHA256 verification, strict `vm_id` binding, scope isolation (Section 4.3), and single-use `jti` tracking prevent cross-VM hijacking and privilege escalation from viewer to guest ICD/agent channels.
3. **Path Traversal Defense**: Both `HFB0`/`HAU0` shared-memory paths and `FileTransferStart.rel_path` **MUST** reject `..` traversal, symlink following (`O_NOFOLLOW`), NUL bytes, and disallowed prefixes.
4. **Shared-Memory & Ancillary Bounds**: All `HFB0`, `HAU0`, and `HPRS` offsets/strides/lengths **MUST** be overflow-checked against actual mapped file / allocation sizes before dereference, and `HPRS` Unix peers **MUST** be authenticated via `SO_PEERCRED`.
5. **Secret Hygiene**: Tickets, `token` / `auth_token` parameters, and `session_token` values **MUST** be redacted from logs, crash traces, and diagnostic URIs.

---

## 15. Protocol Conformance and Interoperability Test Matrix

Any conforming host, client, or VMM implementation **MUST** pass the following protocol-level verification tests:

| ID | Category | Conformance Requirement & Pass Criteria |
|---|---|---|
| **T1** | Wire Framing | All 28 `MsgType` opcodes round-trip identically; unknown tags, bad magic, wrong version, and `payload_len > 16 KiB` pre-auth or `> 64 MiB` post-auth are rejected without allocating oversized buffers. |
| **T2** | Auth & Isolation | Valid 2-part/3-part/4-part HMAC tickets succeed; expired, replayed `jti`, wrong `vm_id`, and `viewer`-on-guest-listener attempts return `AuthAck { ok: false }` and close cleanly. |
| **T3** | Cold-Connect RTT | A `Ping` (`0x40`) sent immediately upon receiving `AuthAck` (`t = 0 ms`, before the first video frame) receives a matching `Pong` (`0x41`) in **`< 25 ms`** (loopback target `p50 < 0.5 ms`, `p99 < 2 ms`). |
| **T4** | Zero-Reorder & BT.709 VUI | Parsed live SPS NAL / `ffprobe` confirms `vui_parameters_present_flag == 1`, `bitstream_restriction_flag == 1`, `color_primaries = bt709`, `color_transfer = bt709`, `color_space = bt709`, `color_range = tv`, zero B-frames (`has_b_frames == 0`), full-quality 1080p IDR (`lowDelayKeyFrameScale = 0`, 0.5 s VBV), and for H.264 `max_num_reorder_frames == 0` / `max_dec_frame_buffering == 1`, or for HEVC `sps_max_num_reorder_pics[i] == 0` / `sps_max_dec_pic_buffering_minus1[i] == 0`. |
| **T5** | 1-In / 1-Out Decode | Feeding 1 IDR + 11 P-frames (finite UI close animation with zero trailing frames) into a hardware Vulkan Video decoder emits **12/12 decoded frames immediately** with **0 trapped frames**. |
| **T6** | Instant IDR Recovery | Sending `BitrateFeedback` (`0x22`, `dropped_frames = 1`) causes the host to transmit an IDR keyframe (`is_keyframe = 1`) within **`< 10 ms`** with zero disconnect, and periodic IDRs occur at least once every `fps * 3` frames (`fps * 3` on NVENC; `fps * 2` on VA-API/SW). |
| **T7** | Pacing & Zero P-Drop | Early-arriving guest frames within 25% of `frame_iv_us` encode immediately without phase drift; pending frames never sleep a flat `16 ms`; client never drops compressed P-frames on queue depth `< 64`. |
| **T8** | SHM & Lock-Free VMM | `HFB0` double-buffer slots remain bit-exact under dirty-rect union; `frame_ready` wakes host in `< 1 ms`; guest disk `fdatasync`/`fsync` does not stall `HFB0` frame gaps (`> 100 ms` gaps = 0 during steady UI animation). |
| **T9** | Pointer Visibility | Over a connected canvas without a native custom cursor bitmap (e.g., Windows framebuffer cursor), `hide_local_cursor == true` and `use_default_arrow == false`; over UI chrome or disconnected, `hide_local_cursor == false` and `use_default_arrow == true`. |
| **T10** | HPRS Zero-Copy | `RegisterSwapchainImage` (168B + `SCM_RIGHTS` FD) -> `PresentSlot` (64B) -> `PresentAck` (48B, `status = 0`) completes with `SO_PEERCRED` enforcement across both TCP and TLS viewers, holds persistent desktop scanout (`0xFFFF_0001` + `PERSISTENT_DESKTOP = 32`) indefinitely until explicit demotion/disconnect, invalidates cached imports on `reg_generation` bump, and forces an IDR keyframe on `DEMOTE_DESKTOP` or 10 s non-persistent lease expiry. |
| **T11** | Multi-GPU & Hygiene | Zero link-time GPU vendor dependencies; hybrid non-NVIDIA GPUs route to VA-API/SW (never NVENC); zero leaked `.ctl`/SHM/socket file descriptors and zero host GPU kernel faults (`Xid`). |
| **T12** | HAU0 Audio Sync & Overrun | Attaching to an active `HAU0` ring snaps `pb_read_pos = pb_write_pos - (pb_write_pos % 4)`; cursor inversion snaps to `wpos`; overrun (`wpos - rpos > ring_size`) snaps to `wpos - 7_680` (40 ms @ 48 kHz stereo S16LE, or `4_096` if smaller) aligned mod 4; `pb_format_gen` reloads rate/channels; `pb_muted != 0` silently drains without emitting `AudioPacket`; outbound chunks stay `<= 16_384 B` and 4-byte aligned. |
| **T13** | Diagnostics, Version & Privacy | All pre-auth rejections log unconditionally at WARN/ERROR and emit `AuthAck { ok: false }` whenever framing is valid; `--headless-diag` exits `3` on wire/AuthAck version mismatch and emits strictly Zero-PII JSON; `daemon-meta.json` publishes live `netns_inode`/`pidns_inode`; `/diag/active-probe` verifies `0 MiB` ephemeral VRAM; `/vm/:id/thumbnail` renders Harbor blue cards + PNG icons with zero full-screen blur. |

---

## 16. Revision History and Errata

| Revision | Date | Summary of Normative Changes |
|---|---|---|
| **1.0** | Dec 2026 | Initial RFC-0001 normative specification covering `IGPU` v1 wire framing, 28 opcodes, zero-reorder VUI, TX pacing, `HFB0`/`HAU0`/HyperionCtl, pointer state machine, `HPRS` v1, multi-GPU staging, and HTTP control plane. |
| **1.1** | Dec 30, 2026 | Closed four gaps/errata uncovered by live debugging and automated Zero-PII diagnostics: **(1)** Added normative `HAU0` attach sync (`rpos = wpos`), overrun recovery (`hau0_effective_read_pos` snap to `wpos - 7_680`), `pb_format_gen` reload, `pb_muted` silent drain, and `16 KiB` outbound `AudioPacket` chunk cap (§6.3, §9.2, T12). **(2)** Mandated unconditional WARN/ERROR pre-auth logging, graceful `AuthAck { ok: false }` on all validly-framed initial failures, sidecar `netns`/`pidns` orphan lifecycle rules + atomic `daemon-meta.json` heartbeat, and Zero-PII `/diag/gpu-caps`, `/diag/active-probe`, and `/vm/:id/debug-trace` endpoints (§4.1, §13, §13.2, T13). **(3)** Codified strict v1 wire version rejection semantics and the `--headless-diag` (exit code `3` on version mismatch) / `--diag-snapshot` Zero-PII diagnostic contract (§3.4, §13.3, T13). **(4)** Codified `HPRS` `DirectZeroCopy` vs `ReadbackShm`/`HybridPresent` arbiter transitions (forced IDR on demotion) and normative Harbor blue window-card privacy thumbnail rules with strict prohibition on full-screen blur (§11.5, §13.1, T10, T13). |
| **1.2** | Jan 2027 | Video quality, persistent HPRS desktop, and protocol audit alignment: **(1)** Upgraded NVENC 12.1 normative profile from `P1`/`ULL`/`lowDelayKeyFrameScale=1`/5-frame VBV/`8_000` kbps to `GUID_PRESET_P4` + `NV_ENC_TUNING_INFO_LOW_LATENCY (2)` + Spatial AQ (`enableAQ = 1`) + `lowDelayKeyFrameScale = 0` + `0.5 s` VBV (`bitrate_kbps * 500`) + `20_000` kbps 1080p initial ABR (`50_000` kbps cap) + mandatory BT.709 limited-range VUI colorimetry across H.264, HEVC, VA-API, and SW fallback encoders (§7.1, §7.3, T4). **(2)** Documented `HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP (32)` / `HPRS_PERSISTENT_DESKTOP_SURFACE_ID (0xFFFF_0001)` non-expiring desktop scanout leases, `reg_generation` FD-reuse cache invalidation, TLS viewer HPRS parity, and HPRS linear CUDA thumbnail readback (§11, §11.1, §11.5, T10). **(3)** Clarified viewer-only `session_token` scope isolation (§4.1), leading-`-` rejection for both URI keys and decoded values (§4.4), and fixed HyperionCtl `mouse_move` field names to `"x"`/`"y"` matching Hyperion VMM (§9.3). |
