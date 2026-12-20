# Windows Packaging & Release Signing

This directory contains the Inno Setup installer script (`infinigpu-client.iss`) and optional third-party runtime assets for `infinigpu-client` on Windows.

## Quick Build

From the repository root (PowerShell / Git Bash on Windows, or Linux with `x86_64-pc-windows-gnu` + Wine + Inno Setup 6):

```bash
./infinigpu/scripts/build-packages.sh exe
```

The resulting installer is written to `infinigpu/dist/Infinibay-Client-<version>-win-x64.exe`.

## Optional USB Redirection Assets

The base installer works without administrator privileges (`PrivilegesRequired=lowest`) and does not require these files. To bundle USB 3.0 redirection support:

### 1. `libusb-1.0.dll` and `usbredirhost.dll`

Place the 64-bit (`x86_64`) runtime DLLs inside:

```text
infinigpu/packaging/windows/dlls/
  libusb-1.0.dll
  usbredirhost.dll
```

- **`libusb-1.0.dll`**: download from the [libusb releases](https://github.com/libusb/libusb/releases) (or MSYS2 `mingw-w64-x86_64-libusb`).
- **`usbredirhost.dll`**: build from [spice/usbredir](https://gitlab.freedesktop.org/spice/usbredir) or copy from MSYS2 `mingw-w64-x86_64-usbredir` (along with any required transitive GLib/MinGW DLLs).

`build-packages.sh` automatically passes `/DDllsDir=...` when `infinigpu/packaging/windows/dlls/` exists, and `infinigpu-client.iss` copies `*.dll` beside `infinigpu-client.exe`.

### 2. UsbDk Driver (`UsbDk_1.0.22_x64.msi`)

Download `UsbDk_1.0.22_x64.msi` from the [UsbDk releases](https://github.com/daynix/UsbDk/releases) and place it at:

```text
infinigpu/packaging/windows/usbdk/UsbDk_1.0.22_x64.msi
```

When present at installer build time, Inno Setup embeds the MSI (`skipifsourcedoesntexist`) and adds an unchecked optional task:

> *Install UsbDk driver for USB redirection (requires administrator privileges)*

Users who opt in will receive a standard UAC prompt from `msiexec.exe`.

## Cross-Compiling / Packaging from Linux (Wine)

When `ISCC.exe` is installed inside `~/.wine/drive_c/Program Files (x86)/Inno Setup 6/ISCC.exe`, `build-packages.sh exe` detects Wine and converts `BinPath`, `OutputDir`, `DllsDir`, and the `.iss` script path via `winepath -w` automatically.

## Code Signing & Notarization in CI

`.github/workflows/release-client.yml` runs automatically on `client-v*.*.*` tags (and manual `workflow_dispatch`). All signing steps are **optional** and skipped when their repository secrets are unset.

### Windows: Azure Trusted Signing

Set the following GitHub Actions secrets to sign both `infinigpu-client.exe` and `Infinibay-Client-<version>-win-x64.exe` with `azure/trusted-signing-action`:

| Secret | Description |
| --- | --- |
| `AZURE_SIGNING_ENDPOINT` | Trusted Signing account endpoint (e.g. `https://eus.codesigning.azure.net/`). Gates the signing steps. |
| `AZURE_SIGNING_ACCOUNT_NAME` | Trusted Signing account name. |
| `AZURE_SIGNING_CERT_PROFILE` | Certificate profile name (Public Trust / Private Trust). |
| `AZURE_CLIENT_ID` | Entra ID application (client) ID (for OIDC federation). |
| `AZURE_TENANT_ID` | Entra ID tenant ID (for OIDC federation). |
| `AZURE_SUBSCRIPTION_ID` | Azure subscription ID (for OIDC federation). |
| `AZURE_CREDENTIALS` | Optional service principal JSON if not using OIDC federation. |

### Windows: SignPath.io (Alternative)

If you use [SignPath.io](https://signpath.io/) (for example via their Open Source program):

1. Create a project and signing policy in SignPath and add a `SIGNPATH_API_TOKEN` repository secret.
2. Replace or supplement the `azure/trusted-signing-action` steps in `.github/workflows/release-client.yml` with `signpath/github-action-submit-signing-request` pointing at `infinigpu/target/release/infinigpu-client.exe` and `infinigpu/dist/Infinibay-Client-*-win-x64.exe`.

### macOS: Developer ID Signing & Notarization

Set the following secrets to sign `Infinibay Client.app` and the universal `.dmg` with hardened runtime, then submit and staple via `xcrun notarytool`:

| Secret | Description |
| --- | --- |
| `APPLE_DEVELOPER_CERT_P12` | Base64-encoded Developer ID Application `.p12` certificate. Gates the signing step. |
| `APPLE_DEVELOPER_CERT_PASSWORD` | Password protecting the `.p12` file. |
| `APPLE_SIGNING_IDENTITY` | Common Name of the signing identity (e.g. `Developer ID Application: Infinibay Inc. (TEAMID)`). |
| `APPLE_ID` | Apple ID email used for notarization. |
| `APPLE_APP_SPECIFIC_PASSWORD` | App-specific password generated at appleid.apple.com. |
| `APPLE_TEAM_ID` | 10-character Apple Developer Team ID. |

### Release Checksums (Minisign)

The release job always publishes `SHA256SUMS`. To also attach `SHA256SUMS.minisig`:

| Secret | Description |
| --- | --- |
| `MINISIGN_KEY` | Contents of the Minisign secret key (`minisign.key`). |
| `MINISIGN_PASSWORD` | Optional passphrase for the secret key (leave empty if unencrypted). |
