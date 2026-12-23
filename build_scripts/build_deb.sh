#!/usr/bin/env bash
# =============================================================================
# Nirqoba Linux Installer - Build a Debian package (.deb)
# Packages the staged Linux payload (dist/package) for /opt/nirqoba and adds
# the /usr/bin/nirqoba symlink, official brand icon and package metadata.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALLER_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PACKAGE_DIR="${INSTALLER_ROOT}/dist/package"
OUT_DIR="${INSTALLER_ROOT}/dist"
VERSION=""
ARCH=""
MAINTAINER="Muhammad Tahmid Ahnaf <this.is.ahnaf101@gmail.com>"
HOMEPAGE="https://github.com/builtbyahnaf/Project-Nirqoba"

usage() {
    cat <<'EOF'
Usage: build_deb.sh [options]

Options:
  --package-dir <dir>   Staged payload directory (default: dist/package)
  --out <dir>           Output directory for the .deb (default: dist)
  --version <version>   Package version (default: assets/version.txt)
  --arch <arch>         Debian architecture (default: derived from compiler ELF)
  -h, --help            Show this help.

Requires dpkg-deb; fakeroot is used only when dpkg-deb lacks
--root-owner-group.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --package-dir) PACKAGE_DIR="$2"; shift 2 ;;
        --out) OUT_DIR="$2"; shift 2 ;;
        --version) VERSION="$2"; shift 2 ;;
        --arch) ARCH="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[DEB] Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

fail() {
    echo "[DEB] ERROR: $*" >&2
    exit 1
}

command -v dpkg-deb >/dev/null 2>&1 || fail "dpkg-deb not found (install dpkg)."
[[ -d "${PACKAGE_DIR}" ]] || fail "Staged package directory not found: ${PACKAGE_DIR}. Run stage_package.sh or 'make stage' first."
COMPILER="${PACKAGE_DIR}/bin/nirqoba"
[[ -x "${COMPILER}" ]] || fail "Staged compiler not found or not executable: ${COMPILER}"

if [[ -z "${VERSION}" ]]; then
    VERSION="$(tr -d ' \t\r\n' < "${INSTALLER_ROOT}/assets/version.txt")"
fi
[[ -n "${VERSION}" ]] || fail "Package version is empty."
if dpkg --validate-version "${VERSION}" >/dev/null 2>&1; then
    :
else
    fail "Invalid Debian package version: ${VERSION}"
fi

# Derive the Debian architecture from the staged ELF when not given explicitly.
ELF_ARCH="$(python3 - "${COMPILER}" <<'PY'
import struct
import sys

path = sys.argv[1]
with open(path, "rb") as f:
    header = f.read(64)
if len(header) < 20 or header[:4] != b"\x7fELF":
    raise SystemExit(f"[DEB] ERROR: staged compiler is not an ELF file: {path}")
if header[4] != 2 or header[5] != 1:
    raise SystemExit(f"[DEB] ERROR: staged compiler must be a 64-bit little-endian ELF: {path}")
e_machine = struct.unpack_from("<H", header, 18)[0]
arch = {62: "amd64", 183: "arm64"}.get(e_machine)
if arch is None:
    raise SystemExit(f"[DEB] ERROR: unsupported ELF machine {e_machine}: {path}")
print(arch)
PY
)" || exit 1
if [[ -z "${ARCH}" ]]; then
    ARCH="${ELF_ARCH}"
fi

ICON_PNG="${INSTALLER_ROOT}/assets/logo/nirqoba-official-logo-512.png"
LICENSE_TXT="${INSTALLER_ROOT}/assets/LICENSE.txt"
[[ -f "${ICON_PNG}" ]] || fail "Official logo PNG missing: ${ICON_PNG}"
[[ -f "${LICENSE_TXT}" ]] || fail "License file missing: ${LICENSE_TXT}"

mkdir -p "${OUT_DIR}"
TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/nrqb-deb-XXXXXX")"
cleanup() { rm -rf "${TMP_ROOT}"; }
trap cleanup EXIT

DEB_ROOT="${TMP_ROOT}/root"
mkdir -p \
    "${DEB_ROOT}/DEBIAN" \
    "${DEB_ROOT}/opt/nirqoba" \
    "${DEB_ROOT}/usr/bin" \
    "${DEB_ROOT}/usr/share/doc/nirqoba" \
    "${DEB_ROOT}/usr/share/icons/hicolor/512x512/apps"

cp -a "${PACKAGE_DIR}/." "${DEB_ROOT}/opt/nirqoba/"
ln -s /opt/nirqoba/bin/nirqoba "${DEB_ROOT}/usr/bin/nirqoba"
install -m 0644 "${LICENSE_TXT}" "${DEB_ROOT}/usr/share/doc/nirqoba/copyright"
install -m 0644 "${ICON_PNG}" "${DEB_ROOT}/usr/share/icons/hicolor/512x512/apps/nirqoba.png"

# Debian dependency list: the compiler is dynamically linked against glibc,
# libgcc and zlib, uses a system C++ driver as its linker, and every linked
# program resolves OpenSSL (-lssl/-lcrypto), which needs the unversioned
# libssl.so/libcrypto.so development symlinks.
GLIBC_MIN="$(strings "${COMPILER}" 2>/dev/null | grep -oE 'GLIBC_[0-9]+\.[0-9]+' | sort -Vu | tail -n 1 | sed 's/^GLIBC_//' || true)"
DEPENDS="libgcc-s1, libssl-dev, zlib1g, g++ | clang"
if [[ -n "${GLIBC_MIN}" ]]; then
    DEPENDS="libc6 (>= ${GLIBC_MIN}), ${DEPENDS}"
else
    DEPENDS="libc6, ${DEPENDS}"
fi

INSTALLED_SIZE="$(du -sk "${DEB_ROOT}" | awk '{print $1}')"

cat > "${DEB_ROOT}/DEBIAN/control" <<EOF
Package: nirqoba
Version: ${VERSION}
Section: devel
Priority: optional
Architecture: ${ARCH}
Maintainer: ${MAINTAINER}
Installed-Size: ${INSTALLED_SIZE}
Depends: ${DEPENDS}
Homepage: ${HOMEPAGE}
Description: compiler for the Nirqoba programming language
 The Nirqoba compiler and standard library for Linux, including runtime and
 opt-in shim archives, examples and documentation.
EOF
chmod 0644 "${DEB_ROOT}/DEBIAN/control"

# Normalize directory permissions (staging may inherit a permissive umask).
find "${DEB_ROOT}" -type d -exec chmod 0755 {} +

# Record checksums for regular files (Debian md5sums format).
(
    cd "${DEB_ROOT}"
    find . -path ./DEBIAN -prune -o -type f -printf '%P\0' \
        | LC_ALL=C sort -z \
        | xargs -0 -r md5sum
) > "${DEB_ROOT}/DEBIAN/md5sums"
chmod 0644 "${DEB_ROOT}/DEBIAN/md5sums"

OUT_DEB="${OUT_DIR}/nirqoba_${VERSION}_${ARCH}.deb"
rm -f "${OUT_DEB}"

if dpkg-deb --help 2>&1 | grep -q -- '--root-owner-group'; then
    dpkg-deb --build --root-owner-group "${DEB_ROOT}" "${OUT_DEB}"
elif command -v fakeroot >/dev/null 2>&1; then
    fakeroot dpkg-deb --build "${DEB_ROOT}" "${OUT_DEB}"
else
    fail "dpkg-deb lacks --root-owner-group and fakeroot is not installed."
fi

echo "[DEB] Built ${OUT_DEB} ($(du -h "${OUT_DEB}" | awk '{print $1}'), version ${VERSION}, ${ARCH})"
