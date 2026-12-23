#!/usr/bin/env bash
# =============================================================================
# Nirqoba Linux Installer - Stage the Linux package payload
# Stages the compiler ELF, Linux runtime archives, standard library, examples,
# and documentation into linux_installer/dist/package.
#
# The payload is gated on a genuine Linux ELF compiler. A Windows PE binary
# (nirqoba.exe) or any other non-ELF file is rejected.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALLER_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${INSTALLER_ROOT}/.." && pwd)"

COMPILER_BIN="${INSTALLER_ROOT}/dist/linux/bin/nirqoba"
RUNTIME_DIR="${INSTALLER_ROOT}/dist/linux-runtime"
STAGE_ROOT="${INSTALLER_ROOT}/dist/package"
TOOLCHAIN_JSON=""
ALLOW_MISSING_RUNTIME=0

usage() {
    cat <<'EOF'
Usage: stage_package.sh [options]

Options:
  --bin <path>              Linux ELF64 nirqoba compiler binary
                            (default: linux_installer/dist/linux/bin/nirqoba)
  --runtime-dir <dir>       Directory containing libnirqoba_runtime.a and
                            libnirqoba_runtime_debug.a
                            (default: linux_installer/dist/linux-runtime)
  --out <dir>               Staging directory
                            (default: linux_installer/dist/package)
  --toolchain-json <file>   Optional Linux toolchain.json to ship under
                            toolchain/toolchain.json; when omitted a matching
                            file from --runtime-dir is used if present.
  --allow-missing-runtime   Development-only: stage without runtime archives.
  -h, --help                Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bin) COMPILER_BIN="$2"; shift 2 ;;
        --runtime-dir) RUNTIME_DIR="$2"; shift 2 ;;
        --out) STAGE_ROOT="$2"; shift 2 ;;
        --toolchain-json) TOOLCHAIN_JSON="$2"; shift 2 ;;
        --allow-missing-runtime) ALLOW_MISSING_RUNTIME=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[STAGE] Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

fail() {
    echo "[STAGE] ERROR: $*" >&2
    exit 1
}

# --- Validate the compiler binary -------------------------------------------
[[ -f "${COMPILER_BIN}" ]] || fail "Linux compiler binary not found: ${COMPILER_BIN}. Build it first (see build_linux_compiler.sh)."

# Inspect ELF header with Python so the check does not depend on `file`.
python3 - "${COMPILER_BIN}" <<'PY'
import struct
import sys

path = sys.argv[1]
with open(path, "rb") as f:
    header = f.read(64)
if len(header) < 24:
    raise SystemExit(f"[STAGE] ERROR: compiler is too small to be an ELF: {path}")
if header[:2] == b"MZ":
    raise SystemExit(
        f"[STAGE] ERROR: refusing to package a Windows PE executable: {path}\n"
        "         The Linux installer payload must contain a genuine Linux ELF nirqoba binary."
    )
if header[:4] != b"\x7fELF":
    raise SystemExit(f"[STAGE] ERROR: compiler is not an ELF binary: {path}")
if header[4] != 2 or header[5] != 1:
    raise SystemExit(f"[STAGE] ERROR: compiler must be a 64-bit little-endian ELF: {path}")
e_type, e_machine = struct.unpack_from("<HH", header, 16)
if e_type not in (2, 3):
    raise SystemExit(f"[STAGE] ERROR: compiler ELF is not executable (type {e_type}): {path}")
names = {62: "x86_64", 183: "aarch64"}
if e_machine not in names:
    raise SystemExit(f"[STAGE] ERROR: unsupported ELF machine {e_machine}: {path}")
print(f"[STAGE] Verified {names[e_machine]} ELF64 compiler: {path}")
PY

# --- Validate inputs ---------------------------------------------------------
[[ -d "${REPO_ROOT}/lib/std" ]] || fail "Standard library directory missing: ${REPO_ROOT}/lib/std"

RUNTIME_PROD="${RUNTIME_DIR}/libnirqoba_runtime.a"
RUNTIME_DEBUG="${RUNTIME_DIR}/libnirqoba_runtime_debug.a"
SHIM_ARCHIVES=(
    libnirqoba_sqlite.a
    libnirqoba_image.a
    libnirqoba_audio.a
    libnirqoba_font.a
)
if [[ ${ALLOW_MISSING_RUNTIME} -eq 0 ]]; then
    [[ -f "${RUNTIME_PROD}" ]] || fail "Linux runtime archive missing: ${RUNTIME_PROD}. Build the Linux runtime first (or pass --allow-missing-runtime for a compiler-only development stage)."
    [[ -f "${RUNTIME_DEBUG}" ]] || fail "Linux debug runtime archive missing: ${RUNTIME_DEBUG}."
    for archive in "${SHIM_ARCHIVES[@]}"; do
        [[ -f "${RUNTIME_DIR}/${archive}" ]] || fail "Linux opt-in shim archive missing: ${RUNTIME_DIR}/${archive}. Build it first (or pass --allow-missing-runtime for a development stage)."
    done
fi
[[ -f "${INSTALLER_ROOT}/assets/fonts/selawk.ttf" ]] || fail "Bundled font missing: ${INSTALLER_ROOT}/assets/fonts/selawk.ttf"

if [[ -z "${TOOLCHAIN_JSON}" && -f "${RUNTIME_DIR}/toolchain.json" ]]; then
    TOOLCHAIN_JSON="${RUNTIME_DIR}/toolchain.json"
fi
if [[ -n "${TOOLCHAIN_JSON}" && ! -f "${TOOLCHAIN_JSON}" ]]; then
    fail "toolchain.json not found: ${TOOLCHAIN_JSON}"
fi

# --- Stage into a clean directory -------------------------------------------
rm -rf "${STAGE_ROOT}"
mkdir -p \
    "${STAGE_ROOT}/bin" \
    "${STAGE_ROOT}/lib/std" \
    "${STAGE_ROOT}/lib/sqlite" \
    "${STAGE_ROOT}/lib/audio" \
    "${STAGE_ROOT}/share/fonts" \
    "${STAGE_ROOT}/examples" \
    "${STAGE_ROOT}/docs" \
    "${STAGE_ROOT}/toolchain"

install -m 0755 "${COMPILER_BIN}" "${STAGE_ROOT}/bin/nirqoba"

# Publish every runtime archive available. The production, debug, and opt-in
# shim archives (sqlite/image/audio/font) all resolve from the installed lib/.
if [[ -d "${RUNTIME_DIR}" ]]; then
    shopt -s nullglob
    runtime_archives=("${RUNTIME_DIR}"/libnirqoba_*.a)
    shopt -u nullglob
    for archive in "${runtime_archives[@]}"; do
        install -m 0644 "${archive}" "${STAGE_ROOT}/lib/$(basename "${archive}")"
    done
fi

cp -R "${REPO_ROOT}/lib/std/." "${STAGE_ROOT}/lib/std/"
[[ -f "${REPO_ROOT}/lib/sqlite/sqlite.nrqba" ]] || fail "sqlite module missing: ${REPO_ROOT}/lib/sqlite"
cp -R "${REPO_ROOT}/lib/sqlite/." "${STAGE_ROOT}/lib/sqlite/"
[[ -f "${REPO_ROOT}/lib/audio/audio.nrqba" ]] || fail "audio module missing: ${REPO_ROOT}/lib/audio"
cp -R "${REPO_ROOT}/lib/audio/." "${STAGE_ROOT}/lib/audio/"

# A font ships with the payload so the installed compiler can be sanity-checked
# offline without relying on host font directories.
install -m 0644 "${INSTALLER_ROOT}/assets/fonts/selawk.ttf" "${STAGE_ROOT}/share/fonts/selawk.ttf"
[[ -f "${INSTALLER_ROOT}/assets/fonts/LICENSE.txt" ]] && \
    install -m 0644 "${INSTALLER_ROOT}/assets/fonts/LICENSE.txt" "${STAGE_ROOT}/share/fonts/LICENSE.txt"

if [[ -d "${REPO_ROOT}/examples" ]]; then
    cp -R "${REPO_ROOT}/examples/." "${STAGE_ROOT}/examples/"
fi
if [[ -d "${REPO_ROOT}/docs" ]]; then
    cp -R "${REPO_ROOT}/docs/." "${STAGE_ROOT}/docs/"
fi

[[ -f "${REPO_ROOT}/README.md" ]] && install -m 0644 "${REPO_ROOT}/README.md" "${STAGE_ROOT}/README.md"
[[ -f "${REPO_ROOT}/LICENSE" ]] && install -m 0644 "${REPO_ROOT}/LICENSE" "${STAGE_ROOT}/LICENSE"
if [[ -f "${REPO_ROOT}/toolchain/versions.lock.json" ]]; then
    install -m 0644 "${REPO_ROOT}/toolchain/versions.lock.json" "${STAGE_ROOT}/toolchain/versions.lock.json"
fi
if [[ -n "${TOOLCHAIN_JSON}" ]]; then
    install -m 0644 "${TOOLCHAIN_JSON}" "${STAGE_ROOT}/toolchain/toolchain.json"
fi

# Record the package version next to the payload (not installed into /opt).
printf '%s\n' "$(tr -d ' \t\r\n' < "${INSTALLER_ROOT}/assets/version.txt")" > "${STAGE_ROOT}/.version.tmp"
PACKAGE_VERSION="$(cat "${STAGE_ROOT}/.version.tmp")"
rm -f "${STAGE_ROOT}/.version.tmp"
printf '%s\n' "${PACKAGE_VERSION}" > "${STAGE_ROOT}/VERSION"

# Remove files that must never be in a Linux payload.
find "${STAGE_ROOT}" -type f \( -iname '*.exe' -o -iname '*.dll' -o -iname '*.lib' -o -iname '*.pdb' -o -iname '*.obj' \) -print -delete

if [[ ${ALLOW_MISSING_RUNTIME} -eq 0 ]]; then
    [[ -x "${STAGE_ROOT}/bin/nirqoba" ]] || fail "Staged compiler is not executable."
fi

FILE_COUNT="$(find "${STAGE_ROOT}" -type f | wc -l | tr -d ' ')"
TOTAL_BYTES="$(du -sb "${STAGE_ROOT}" | awk '{print $1}')"
echo "[STAGE] Staged ${FILE_COUNT} files (${TOTAL_BYTES} bytes) in ${STAGE_ROOT}"
if [[ ${ALLOW_MISSING_RUNTIME} -ne 0 && ! -f "${STAGE_ROOT}/lib/libnirqoba_runtime.a" ]]; then
    echo "[STAGE] WARNING: development stage without Linux runtime archives." >&2
fi
