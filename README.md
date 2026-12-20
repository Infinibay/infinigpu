# InfiniGPU & Infinibay Client

Hardware GPU streaming engine (`infinigpu-host`) and native multiplatform desktop viewer (**Infinibay Client**, *powered by InfiniGPU*) for [Infinibay](https://github.com/infinibay/infinibay).

## Components

| Crate | Binary / Artifact | Role |
|---|---|---|
| `crates/infinigpu-host` | `infinigpu-host` | Host-side DMA-BUF capture, NVENC/VA-API hardware encoding, audio/mic, USB redirection, and Vulkan/CUDA RPC server |
| `crates/infinigpu-client` | `infinigpu-client` (symlinked as `infinibay-client` on Linux) | **Infinibay Client** — native low-latency desktop viewer & launcher (GPUI + winit fallback) |
| `crates/infinigpu-proto` | Library | Wire protocol, TLS, and URI parser (`infinibay://connect?...` + legacy `infinigpu://...`) |
| `crates/infinigpu-vk-icd` | Vulkan ICD | Guest Vulkan pass-through ICD |
| `crates/infinigpu-cuda-proxy` | CUDA proxy | Guest CUDA forwarding library |

## URI Schemes & Connection Files

Infinibay Client registers:
- **Primary URI scheme:** `infinibay://connect?host=<host>&port=<port>&vm=<id>&ticket=<ticket>[&name=<label>]`
- **Legacy URI scheme (backward-compatible):** `infinigpu://[ticket@]<host>[:<port>][/<vm-id>]`
- **Connection files:** `*.infinibay` (`application/x-infinibay-connection`)

## Local Development (Linux)

```bash
# Build and register Infinibay Client (symlinks ~/.local/bin/infinibay-client -> infinigpu-client)
./scripts/install-dev-client.sh

# Build distributable packages (.deb, .AppImage, .dmg, .exe)
./scripts/build-packages.sh
```

## Release Artifacts

Tagged releases (`client-v*.*.*`) publish:
- Windows: `Infinibay-Client-<ver>-win-x64.exe`
- Debian/Ubuntu: `infinibay-client_<ver>_amd64.deb`
- Linux portable: `Infinibay-Client-<ver>.AppImage`
- macOS universal: `Infinibay-Client-<ver>.dmg`

See [packaging/windows/README.md](./packaging/windows/README.md) for Windows signing, UsbDk bundling, and macOS notarization details, and the main repository at <https://github.com/infinibay/infinibay> for full deployment docs.
