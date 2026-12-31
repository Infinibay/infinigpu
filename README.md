<p align="center">
  <a href="https://www.infinibay.net">
    <img src="./docs/assets/banner.png" alt="InfiniGPU & Infinibay Client — 60 FPS Hardware GPU Streaming" width="100%" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/Infinibay/infinigpu/releases/tag/v0.2.1"><img src="https://img.shields.io/badge/Release-v0.2.1-0284c7?style=flat-square" alt="Release v0.2.1" /></a>
  <img src="https://img.shields.io/badge/Language-Demantoid-06b6d4?style=flat-square" alt="Demantoid" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20%C2%B7%20macOS%20%C2%B7%20Linux-06b6d4?style=flat-square" alt="Windows macOS Linux" />
  <img src="https://img.shields.io/badge/dm%20verify-201%2F201%20Theorems-10b981?style=flat-square" alt="201 Verified Theorems" />
  <a href="https://github.com/Infinibay/Infinibay"><img src="https://img.shields.io/badge/Part%20of-Infinibay%20v0.2.1-6366f1?style=flat-square" alt="Part of Infinibay" /></a>
  <img src="https://img.shields.io/badge/License-AGPL--3.0--or--later-334155?style=flat-square" alt="License AGPL-3.0" />
</p>

# InfiniGPU & Infinibay Client

Hardware GPU streaming engine (`infinigpu-host`) and native multiplatform 60 FPS desktop viewer (**Infinibay Client**, *powered by InfiniGPU*) for [Infinibay](https://github.com/Infinibay/Infinibay).

Supports hardware-accelerated encoding across **NVIDIA NVENC**, **AMD & Intel VA-API**, and automatic low-latency **`libx264`** software fallback, with bidirectional audio/mic, USB 3.0 redirection (`usbredir`), clipboard sync, drag-and-drop uploads, 9p shared folders, and 1-click `infinibay://connect` links.

## Download Infinibay Client (`v0.2.1`)

| Platform | Package | Direct Download |
| :--- | :--- | :--- |
| **Windows (x64)** | Inno Setup Installer (registers `infinibay://`) | [Infinibay-Client-win-x64.exe](https://www.infinibay.net/downloads/client/latest/Infinibay-Client-win-x64.exe) · [Portable .zip](https://www.infinibay.net/downloads/client/latest/Infinibay-Client-win-x64-portable.zip) |
| **macOS (Apple Silicon + Intel)** | Universal `.dmg` (`arm64` + `x86_64`) | [Infinibay-Client-macos-universal.dmg](https://www.infinibay.net/downloads/client/latest/Infinibay-Client-macos-universal.dmg) |
| **Linux (x86_64)** | Portable `.AppImage` & Debian/Ubuntu `.deb` | [Infinibay-Client-linux-x86_64.AppImage](https://www.infinibay.net/downloads/client/latest/Infinibay-Client-linux-x86_64.AppImage) · [Ubuntu/Debian .deb](https://www.infinibay.net/downloads/client/latest/infinibay-client-linux-amd64.deb) |
| **Verification** | SHA-256 Checksums | [SHA256SUMS.txt](https://www.infinibay.net/downloads/client/latest/SHA256SUMS.txt) · [GitHub Releases](https://github.com/Infinibay/infinigpu/releases) |

<p align="center">
  <img src="./docs/assets/employee-workspace.jpg" alt="1-Click InfiniGPU Launch from Infinibay /workspace" width="92%" />
  <br />
  <sub><em>1-click desktop launch via <code>infinibay://connect</code> links from the Infinibay <code>/workspace</code> portal directly into the native Demantoid viewer.</em></sub>
</p>

## Components (Pure Demantoid `dm/`)

| Package | Binary / Artifact | Role |
| :--- | :--- | :--- |
| `dm/infinigpu-host` | `infinigpu-host` | Host-side DMA-BUF / HFB0 / Helios persistent-desktop (`0xFFFF_0001`) capture, NVENC / VA-API / `libx264` encoding, Opus audio/mic, USB 3.0 redirection, and privacy thumbnails |
| `dm/infinigpu-client` | `infinigpu-client` (`infinibay-client` on Linux) | **Infinibay Client** — native low-latency 60 FPS desktop viewer, HUD bitrate/FPS telemetry, and headless diagnostic CLI (`infinigpu-diag`) |
| `dm/infinigpu-proto` | Library | Formally verified wire protocol (`RFC-0001`), TLS 1.3, HMAC ticket auth, and URI parser (`infinibay://connect?...` + legacy `infinigpu://...`) |

See [`docs/RFC-0001-STREAMING-PROTOCOL.md`](./docs/RFC-0001-STREAMING-PROTOCOL.md) for the canonical wire protocol specification.

## URI Schemes & Connection Files

Infinibay Client registers:
- **Primary URI scheme:** `infinibay://connect?host=<host>&port=<port>&vm=<id>&ticket=<ticket>[&name=<label>]`
- **Legacy URI scheme (backward-compatible):** `infinigpu://[ticket@]<host>[:<port>][/<vm-id>]`
- **Connection files:** `*.infinibay` (`application/x-infinibay-connection`)

## Local Development (Linux)

```bash
# Run full workspace test suite (259 tests across all 5 crates)
cargo test --locked --workspace -- --test-threads=2

# Build and register Infinibay Client (symlinks ~/.local/bin/infinibay-client -> infinigpu-client)
./scripts/install-dev-client.sh

# Build distributable packages (.deb, .AppImage, .dmg, .exe)
./scripts/build-packages.sh
```

## Release Artifacts

Tagged releases (`v*.*.*` / `client-v*.*.*`) publish:
- Windows: `Infinibay-Client-<ver>-win-x64.exe` & `Infinibay-Client-<ver>-win-x64-portable.zip`
- Debian/Ubuntu: `infinibay-client_<ver>_amd64.deb`
- Linux portable: `Infinibay-Client-<ver>.AppImage`
- macOS universal: `Infinibay-Client-<ver>.dmg`

See [packaging/windows/README.md](./packaging/windows/README.md) for Windows signing, UsbDk bundling, and macOS notarization details, and the main repository at <https://github.com/Infinibay/Infinibay> for full deployment docs.
