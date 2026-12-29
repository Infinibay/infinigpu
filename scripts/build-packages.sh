#!/usr/bin/env bash
set -euo pipefail

# Builds distributable packages for Infinibay Client (`infinigpu-client`, powered by InfiniGPU) into `infinigpu/dist/`.
#
# Supported targets:
#   deb       - Debian/Ubuntu .deb (via cargo-deb or dpkg-deb on Linux)
#   appimage  - Linux .AppImage (via linuxdeploy or appimagetool on Linux)
#   dmg       - macOS Infinibay Client.app + .dmg (via create-dmg or hdiutil on macOS)
#   exe       - Windows Inno Setup .exe (via ISCC/iscc; native Windows or cross-compiled .exe)
#   all       - Attempt all four targets
#   auto      - Build all targets native to the current OS (default)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PKG_DIR="${ROOT_DIR}/packaging"
DIST_DIR="${ROOT_DIR}/dist"
CLIENT_MANIFEST="${ROOT_DIR}/crates/infinigpu-client/Cargo.toml"

VERSION="$(grep -E '^version[[:space:]]*=' "${ROOT_DIR}/Cargo.toml" | head -n 1 | sed -E 's/.*"([^"]+)".*/\1/')"
HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"

SKIP_BUILD=false
UNIVERSAL_MAC=false
TARGETS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [options] [target...]

Targets:
  auto       Build targets supported on this OS (default)
  deb        Build Linux .deb package
  appimage   Build Linux .AppImage package
  dmg        Build macOS .dmg installer (requires macOS)
  exe        Build Windows Inno Setup .exe installer
  all        Try building deb, appimage, dmg, and exe

Options:
  --skip-build   Reuse already-compiled target/release binaries
  --universal    (macOS) Build universal binary (arm64 + x86_64) via lipo
  -h, --help     Show this help message

Examples:
  $(basename "$0")                   # Linux: deb + appimage; macOS: dmg
  $(basename "$0") deb appimage
  $(basename "$0") --skip-build deb
  $(basename "$0") --universal dmg
  $(basename "$0") exe
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-build) SKIP_BUILD=true ;;
    --universal) UNIVERSAL_MAC=true ;;
    -h|--help) usage; exit 0 ;;
    auto|all|deb|appimage|dmg|exe) TARGETS+=("$1") ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=("auto")
fi

# Expand auto/all
EXPANDED=()
for t in "${TARGETS[@]}"; do
  case "$t" in
    auto)
      case "$HOST_OS" in
        Linux) EXPANDED+=("deb" "appimage") ;;
        Darwin) EXPANDED+=("dmg") ;;
        MINGW*|MSYS*|CYGWIN*) EXPANDED+=("exe") ;;
        *) echo "ERROR: Unsupported host OS '${HOST_OS}'" >&2; exit 1 ;;
      esac
      ;;
    all) EXPANDED+=("deb" "appimage" "dmg" "exe") ;;
    *) EXPANDED+=("$t") ;;
  esac
done

mkdir -p "$DIST_DIR"

LINUX_BUILT=false
ensure_linux_release() {
  if [[ "$SKIP_BUILD" == "true" || "$LINUX_BUILT" == "true" ]]; then
    return
  fi
  echo "==> Building infinigpu-client (release, Linux ${HOST_ARCH})..."
  cargo build --release --manifest-path "${ROOT_DIR}/Cargo.toml" -p infinigpu-client
  LINUX_BUILT=true
}

deb_arch() {
  case "$HOST_ARCH" in
    x86_64|amd64) echo "amd64" ;;
    aarch64|arm64) echo "arm64" ;;
    *) echo "$HOST_ARCH" ;;
  esac
}

build_deb() {
  if [[ "$HOST_OS" != "Linux" ]]; then
    echo "ERROR: 'deb' target must be built on Linux (current OS: ${HOST_OS})." >&2
    return 1
  fi
  ensure_linux_release
  local arch out_deb
  arch="$(deb_arch)"
  out_deb="${DIST_DIR}/infinibay-client_${VERSION}_${arch}.deb"

  if command -v cargo-deb >/dev/null 2>&1; then
    echo "==> Packaging .deb via cargo-deb..."
    cargo deb --manifest-path "$CLIENT_MANIFEST" --no-build --output "$out_deb"
  elif command -v dpkg-deb >/dev/null 2>&1; then
    echo "==> Packaging .deb via dpkg-deb..."
    local stage
    stage="$(mktemp -d)"
    trap 'rm -rf "$stage"' RETURN
    install -Dm0755 "${ROOT_DIR}/target/release/infinigpu-client" "${stage}/usr/bin/infinigpu-client"
    ln -sfn infinigpu-client "${stage}/usr/bin/infinibay-client"
    install -Dm0644 "${PKG_DIR}/linux/infinibay-client.desktop" "${stage}/usr/share/applications/infinibay-client.desktop"
    install -Dm0644 "${PKG_DIR}/linux/infinibay-connection.xml" "${stage}/usr/share/mime/packages/infinibay-connection.xml"
    install -Dm0644 "${PKG_DIR}/linux/70-infinigpu-usb.rules" "${stage}/etc/udev/rules.d/70-infinigpu-usb.rules"
    install -Dm0644 "${PKG_DIR}/linux/infinibay-client.svg" "${stage}/usr/share/icons/hicolor/scalable/apps/infinibay-client.svg"
    install -Dm0755 "${PKG_DIR}/linux/postinst" "${stage}/DEBIAN/postinst"
    install -Dm0755 "${PKG_DIR}/linux/postrm" "${stage}/DEBIAN/postrm"
    local installed_kb
    installed_kb="$(du -sk "$stage" | awk '{print $1}')"
    cat > "${stage}/DEBIAN/control" <<EOF
Package: infinibay-client
Provides: infinigpu-client
Replaces: infinigpu-client
Conflicts: infinigpu-client
Version: ${VERSION}
Section: net
Priority: optional
Architecture: ${arch}
Installed-Size: ${installed_kb}
Maintainer: Infinibay Engineering <support@infinibay.net>
Depends: libusb-1.0-0, libusbredirhost1t64 | libusbredirhost1, libasound2t64 | libasound2, libxkbcommon0, libxkbcommon-x11-0, libxcb1, libxcb-xkb1, libwayland-client0 | libx11-6
Description: Infinibay Client (powered by InfiniGPU) - low-latency GPU desktop viewer
 Native Infinibay Client (powered by InfiniGPU) with 1-click connect
 (infinibay:// and .infinibay files, plus legacy infinigpu://), floating
 toolbar, USB 3.0 redirection, audio/mic, and file transfer support.
EOF
    dpkg-deb --build --root-owner-group "$stage" "$out_deb"
    rm -rf "$stage"
    trap - RETURN
  else
    echo "ERROR: Neither 'cargo-deb' nor 'dpkg-deb' is installed." >&2
    echo "Install one with: cargo install cargo-deb   (or: sudo apt install dpkg)" >&2
    return 1
  fi
  echo "OK: ${out_deb}"
}

build_appimage() {
  if [[ "$HOST_OS" != "Linux" ]]; then
    echo "ERROR: 'appimage' target must be built on Linux (current OS: ${HOST_OS})." >&2
    return 1
  fi
  ensure_linux_release
  local appdir out_img
  appdir="$(mktemp -d)/AppDir"
  trap 'rm -rf "$(dirname "$appdir")"' RETURN
  out_img="${DIST_DIR}/Infinibay-Client-${VERSION}.AppImage"

  install -Dm0755 "${ROOT_DIR}/target/release/infinigpu-client" "${appdir}/usr/bin/infinigpu-client"
  ln -sfn infinigpu-client "${appdir}/usr/bin/infinibay-client"
  install -Dm0644 "${PKG_DIR}/linux/infinibay-connection.xml" "${appdir}/usr/share/mime/packages/infinibay-connection.xml"
  install -Dm0644 "${PKG_DIR}/linux/infinibay-client.svg" "${appdir}/infinibay-client.svg"
  install -Dm0644 "${PKG_DIR}/linux/infinibay-client.svg" "${appdir}/usr/share/icons/hicolor/scalable/apps/infinibay-client.svg"
  sed 's|Exec=/usr/bin/infinigpu-client|Exec=infinigpu-client|' \
    "${PKG_DIR}/linux/infinibay-client.desktop" > "${appdir}/infinibay-client.desktop"

  # Bundle non-base DT_NEEDED shared libraries so the AppImage runs on minimal Linux distros.
  mkdir -p "${appdir}/usr/lib"
  local bundled_libs=(
    "libusbredirhost.so.1"
    "libusbredirparser.so.1"
    "libusb-1.0.so.0"
    "libxkbcommon-x11.so.0"
    "libxkbcommon.so.0"
    "libxcb-xkb.so.1"
  )
  local ldd_out
  ldd_out="$(ldd "${appdir}/usr/bin/infinigpu-client" 2>/dev/null || true)"
  for soname in "${bundled_libs[@]}"; do
    local resolved
    resolved="$(printf '%s\n' "$ldd_out" | awk -v name="$soname" '$1 == name && $3 ~ /^\// {print $3; exit}')"
    if [[ -z "$resolved" ]]; then
      for lib_dir in /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib /usr/lib64; do
        if [[ -e "${lib_dir}/${soname}" ]]; then
          resolved="${lib_dir}/${soname}"
          break
        fi
      done
    fi
    if [[ -n "$resolved" && -e "$resolved" ]]; then
      cp -L "$resolved" "${appdir}/usr/lib/${soname}"
      chmod 0644 "${appdir}/usr/lib/${soname}"
    else
      echo "WARN: Could not locate ${soname} to bundle into AppImage" >&2
    fi
  done

  cat > "${appdir}/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
export LD_LIBRARY_PATH="${HERE}/usr/lib:${LD_LIBRARY_PATH:-}"
exec "${HERE}/usr/bin/infinigpu-client" "$@"
EOF
  chmod 0755 "${appdir}/AppRun"

  if command -v linuxdeploy >/dev/null 2>&1; then
    echo "==> Packaging AppImage via linuxdeploy..."
    VERSION="$VERSION" OUTPUT="$out_img" linuxdeploy \
      --appdir "$appdir" \
      --executable "${appdir}/usr/bin/infinigpu-client" \
      --desktop-file "${appdir}/infinibay-client.desktop" \
      --icon-file "${appdir}/infinibay-client.svg" \
      --output appimage
  elif command -v appimagetool >/dev/null 2>&1; then
    echo "==> Packaging AppImage via appimagetool..."
    ARCH="$HOST_ARCH" VERSION="$VERSION" appimagetool "$appdir" "$out_img"
  else
    echo "ERROR: Neither 'linuxdeploy' nor 'appimagetool' is installed." >&2
    echo "Download appimagetool from: https://github.com/AppImage/appimagetool/releases" >&2
    return 1
  fi
  rm -rf "$(dirname "$appdir")"
  trap - RETURN
  echo "OK: ${out_img}"
}

build_dmg() {
  if [[ "$HOST_OS" != "Darwin" ]]; then
    echo "ERROR: 'dmg' target must be built on macOS (e.g. GitHub Actions macos-14 runner)." >&2
    return 1
  fi
  local stage app_dir bin_dst arch_label out_dmg
  stage="$(mktemp -d)"
  trap 'rm -rf "$stage"' RETURN
  app_dir="${stage}/Infinibay Client.app"
  bin_dst="${app_dir}/Contents/MacOS/infinigpu-client"
  mkdir -p "${app_dir}/Contents/MacOS" "${app_dir}/Contents/Resources" "${app_dir}/Contents/Frameworks"

  if [[ "$UNIVERSAL_MAC" == "true" ]]; then
    arch_label="universal"
    if [[ "$SKIP_BUILD" == "false" ]]; then
      echo "==> Building infinigpu-client (aarch64 + x86_64 macOS)..."
      cargo build --release --manifest-path "${ROOT_DIR}/Cargo.toml" -p infinigpu-client --target aarch64-apple-darwin
      cargo build --release --manifest-path "${ROOT_DIR}/Cargo.toml" -p infinigpu-client --target x86_64-apple-darwin
    fi
    lipo -create \
      "${ROOT_DIR}/target/aarch64-apple-darwin/release/infinigpu-client" \
      "${ROOT_DIR}/target/x86_64-apple-darwin/release/infinigpu-client" \
      -output "$bin_dst"
  else
    arch_label="$HOST_ARCH"
    if [[ "$SKIP_BUILD" == "false" ]]; then
      echo "==> Building infinigpu-client (release, macOS ${HOST_ARCH})..."
      cargo build --release --manifest-path "${ROOT_DIR}/Cargo.toml" -p infinigpu-client
    fi
    cp "${ROOT_DIR}/target/release/infinigpu-client" "$bin_dst"
  fi
  chmod 0755 "$bin_dst"

  sed "s/__VERSION__/${VERSION}/g" "${PKG_DIR}/macos/Info.plist.in" > "${app_dir}/Contents/Info.plist"

  # Embed any non-system dylibs if dynamically linked (e.g. from Homebrew)
  local libusb_path
  libusb_path="$(otool -L "$bin_dst" | awk '/libusb-1\.0.*\.dylib/ {print $1; exit}')"
  if [[ -n "$libusb_path" && -f "$libusb_path" ]]; then
    local base
    base="$(basename "$libusb_path")"
    cp "$libusb_path" "${app_dir}/Contents/Frameworks/${base}"
    chmod 0755 "${app_dir}/Contents/Frameworks/${base}"
    install_name_tool -id "@executable_path/../Frameworks/${base}" "${app_dir}/Contents/Frameworks/${base}"
    install_name_tool -change "$libusb_path" "@executable_path/../Frameworks/${base}" "$bin_dst"
  fi

  echo "==> Checking macOS dynamic library dependencies..."
  if [[ "$UNIVERSAL_MAC" == "true" ]]; then
    for slice in arm64 x86_64; do
      echo "  [otool -arch ${slice} -L]"
      otool -arch "$slice" -L "$bin_dst"
      if otool -arch "$slice" -L "$bin_dst" | grep -qE '/opt/homebrew|/usr/local'; then
        echo "ERROR: Unbundled Homebrew/local dylib found in ${slice} slice!" >&2
        return 1
      fi
    done
  else
    otool -L "$bin_dst"
    if otool -L "$bin_dst" | grep -qE '/opt/homebrew|/usr/local'; then
      echo "ERROR: Unbundled Homebrew/local dylib found in binary!" >&2
      return 1
    fi
  fi

  # Strip extended attributes and code-sign the entire .app bundle.
  # CRITICAL on Apple Silicon (arm64): lipo / install_name_tool invalidate Mach-O
  # signatures, and macOS immediately SIGKILLs binaries with invalid signatures.
  xattr -cr "$app_dir" 2>/dev/null || true
  local sign_id="${APPLE_SIGNING_IDENTITY:--}"
  local entitlements="${PKG_DIR}/macos/entitlements.plist"
  local ent_args=()
  if [[ -f "$entitlements" ]]; then
    ent_args=(--entitlements "$entitlements")
  fi
  echo "==> Code-signing ${app_dir} (identity: ${sign_id})..."
  if compgen -G "${app_dir}/Contents/Frameworks/*.dylib" >/dev/null 2>&1; then
    for dylib in "${app_dir}/Contents/Frameworks/"*.dylib; do
      codesign --force --sign "$sign_id" "$dylib"
    done
  fi
  codesign --force --sign "$sign_id" "${ent_args[@]}" "$bin_dst"
  codesign --force --deep --sign "$sign_id" "${ent_args[@]}" "$app_dir"
  codesign --verify --deep --strict --verbose=2 "$app_dir"

  # Smoke-test the signed binary directly on the build runner
  echo "==> Smoke-testing signed macOS bundle binary..."
  "$bin_dst" --version
  "$bin_dst" -psn_0_123456 --version

  out_dmg="${DIST_DIR}/Infinibay-Client-${VERSION}.dmg"
  rm -f "$out_dmg"
  if command -v create-dmg >/dev/null 2>&1; then
    echo "==> Packaging .dmg via create-dmg..."
    create-dmg \
      --volname "Infinibay Client ${VERSION}" \
      --window-size 600 400 \
      --icon-size 100 \
      --app-drop-link 425 180 \
      --icon "Infinibay Client.app" 175 180 \
      "$out_dmg" "$app_dir"
  else
    echo "==> Packaging .dmg via hdiutil..."
    ln -s /Applications "${stage}/Applications"
    hdiutil create -volname "Infinibay Client ${VERSION}" -srcfolder "$stage" -ov -format UDZO "$out_dmg"
  fi
  rm -rf "$stage"
  trap - RETURN
  echo "OK: ${out_dmg}"
}

build_exe() {
  local win_bin=""
  local iss_file="${PKG_DIR}/windows/infinigpu-client.iss"
  local dlls_dir="${PKG_DIR}/windows/dlls"

  case "$HOST_OS" in
    MINGW*|MSYS*|CYGWIN*)
      if [[ "$SKIP_BUILD" == "false" ]]; then
        echo "==> Building infinigpu-client.exe (release, Windows)..."
        cargo build --release --manifest-path "${ROOT_DIR}/Cargo.toml" -p infinigpu-client
      fi
      win_bin="${ROOT_DIR}/target/release/infinigpu-client.exe"
      ;;
    Linux)
      if [[ "$SKIP_BUILD" == "false" ]]; then
        echo "==> Cross-compiling infinigpu-client.exe (x86_64-pc-windows-gnu)..."
        cargo build --release --manifest-path "${ROOT_DIR}/Cargo.toml" -p infinigpu-client --target x86_64-pc-windows-gnu
      fi
      win_bin="${ROOT_DIR}/target/x86_64-pc-windows-gnu/release/infinigpu-client.exe"
      ;;
    *)
      echo "ERROR: 'exe' target should be built on Windows (or Linux with x86_64-pc-windows-gnu + Inno Setup)." >&2
      return 1
      ;;
  esac

  if [[ ! -f "$win_bin" ]]; then
    echo "ERROR: Windows binary not found at ${win_bin}." >&2
    return 1
  fi

  local iscc_cmd=()
  local use_wine=false
  if command -v iscc >/dev/null 2>&1; then
    iscc_cmd=(iscc)
  elif command -v ISCC.exe >/dev/null 2>&1; then
    iscc_cmd=(ISCC.exe)
  elif [[ -x "/c/Program Files (x86)/Inno Setup 6/ISCC.exe" ]]; then
    iscc_cmd=("/c/Program Files (x86)/Inno Setup 6/ISCC.exe")
  elif [[ "$HOST_OS" == "Linux" ]] && command -v wine >/dev/null 2>&1 && [[ -f "${HOME}/.wine/drive_c/Program Files (x86)/Inno Setup 6/ISCC.exe" ]]; then
    iscc_cmd=(wine "${HOME}/.wine/drive_c/Program Files (x86)/Inno Setup 6/ISCC.exe")
    use_wine=true
  else
    echo "ERROR: Inno Setup compiler (ISCC) not found." >&2
    echo "On Windows: winget install JRSoftware.InnoSetup" >&2
    echo "Note: compiled binary is ready at ${win_bin}" >&2
    return 1
  fi

  local iscc_bin="$win_bin"
  local iscc_out_dir="$DIST_DIR"
  local iscc_dlls_dir="$dlls_dir"
  local iscc_iss_file="$iss_file"
  if [[ "$use_wine" == "true" ]]; then
    if ! command -v winepath >/dev/null 2>&1; then
      echo "ERROR: 'winepath' is required when running ISCC.exe under Wine." >&2
      return 1
    fi
    iscc_bin="$(winepath -w "$win_bin")"
    iscc_out_dir="$(winepath -w "$DIST_DIR")"
    iscc_iss_file="$(winepath -w "$iss_file")"
    if [[ -d "$dlls_dir" ]]; then
      iscc_dlls_dir="$(winepath -w "$dlls_dir")"
    fi
  fi

  local extra_args=()
  if [[ -d "$dlls_dir" ]]; then
    extra_args+=("/DDllsDir=${iscc_dlls_dir}")
  fi

  echo "==> Packaging .exe via Inno Setup..."
  "${iscc_cmd[@]}" \
    "/DAppVersion=${VERSION}" \
    "/DBinPath=${iscc_bin}" \
    "/DOutputDir=${iscc_out_dir}" \
    "${extra_args[@]}" \
    "$iscc_iss_file"
  echo "OK: ${DIST_DIR}/Infinibay-Client-${VERSION}-win-x64.exe"
}

echo "Infinibay Client Packager v${VERSION} (host: ${HOST_OS}/${HOST_ARCH})"
echo "Targets: ${EXPANDED[*]}"
echo ""

FAILED=0
for t in "${EXPANDED[@]}"; do
  case "$t" in
    deb) build_deb || FAILED=1 ;;
    appimage) build_appimage || FAILED=1 ;;
    dmg) build_dmg || FAILED=1 ;;
    exe) build_exe || FAILED=1 ;;
  esac
done

# Generate SHA256SUMS for built artifacts
if compgen -G "${DIST_DIR}/*" >/dev/null 2>&1; then
  (
    cd "$DIST_DIR"
    rm -f SHA256SUMS
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum * > SHA256SUMS
    elif command -v shasum >/dev/null 2>&1; then
      shasum -a 256 * > SHA256SUMS
    fi
  )
  echo ""
  echo "Artifacts in ${DIST_DIR}:"
  ls -lh "$DIST_DIR"
fi

exit "$FAILED"
