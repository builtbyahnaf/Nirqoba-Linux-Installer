#!/usr/bin/env bash
# =============================================================================
# Nirqoba Linux Installer - Build the Linux-native compiler and runtime
#
# Stages the tracked Nirqoba compiler/runtime sources into a private build tree,
# overlays the Linux/POSIX sources from runtime_linux/ and compiler_linux/, and
# builds with the host C++ toolchain against an LLVM + MLIR 23.1 SDK:
#
#   <build>/src/       staged source tree (never the tracked tree)
#   <build>/build/     CMake build tree
#
# Outputs:
#   linux_installer/dist/linux/bin/nirqoba                 ELF64 compiler driver
#   linux_installer/dist/linux-runtime/libnirqoba_runtime.a
#   linux_installer/dist/linux-runtime/libnirqoba_runtime_debug.a
#
# This must run on Linux (the build links the Linux LLVM/MLIR SDK and targets
# the host ELF ABI). See linux_installer/README.md for prerequisites.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALLER_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${INSTALLER_ROOT}/.." && pwd)"

BUILD_ROOT="${BUILD_ROOT:-${INSTALLER_ROOT}/build/linux-compiler}"
SRC_DIR="${SRC_DIR:-${BUILD_ROOT}/src}"
CMAKE_BUILD_DIR="${CMAKE_BUILD_DIR:-${BUILD_ROOT}/build}"
DIST_LINUX_DIR="${DIST_LINUX_DIR:-${INSTALLER_ROOT}/dist/linux}"
DIST_RUNTIME_DIR="${DIST_RUNTIME_DIR:-${INSTALLER_ROOT}/dist/linux-runtime}"

CMAKE="${CMAKE:-cmake}"
JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
NIRQOBA_BUILD_SHIMS="${NIRQOBA_BUILD_SHIMS:-ON}"

LLVM_SDK="${LLVM_SDK:-}"
LLVM_DIR="${LLVM_DIR:-}"
MLIR_DIR="${MLIR_DIR:-}"
TOOLCHAIN_JSON="${TOOLCHAIN_JSON:-}"
CLEAN=0
RECONFIGURE=0

usage() {
    cat <<'EOF'
Usage: build_linux_compiler.sh [options]

Options:
  --llvm-sdk <prefix>       LLVM/MLIR 23.1 SDK prefix (contains lib/cmake/llvm
                            and lib/cmake/mlir). Also read from LLVM_SDK.
  --llvm-dir <dir>          Explicit directory containing LLVMConfig.cmake.
  --mlir-dir <dir>          Explicit directory containing MLIRConfig.cmake.
  --toolchain-json <file>   Optional Linux toolchain.json to ship with the
                            runtime archives (stage_package.sh installs it as
                            toolchain/toolchain.json when present).
  --build-type <type>       CMake build type (default: Release).
  --jobs <n>                Parallel build jobs (default: CPU count).
  --no-shims                Do not build the optional opt-in shim archives
                            (sqlite/image/audio/font).
  --clean                   Remove the staged sources and CMake build tree
                            before starting.
  --reconfigure             Force a fresh CMake configure.
  -h, --help                Show this help.

Environment:
  LLVM_SDK, LLVM_DIR, MLIR_DIR, TOOLCHAIN_JSON, BUILD_ROOT, SRC_DIR,
  CMAKE_BUILD_DIR, DIST_LINUX_DIR, DIST_RUNTIME_DIR, JOBS, BUILD_TYPE,
  NIRQOBA_BUILD_SHIMS (ON/OFF), NIRQOBA_THIRD_PARTY_DIR, CMAKE, CC, CXX.

If no LLVM/MLIR directory is given, the script searches common Linux
installation prefixes (including /usr/lib/llvm-*/lib/cmake/llvm).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --llvm-sdk) LLVM_SDK="$2"; shift 2 ;;
        --llvm-dir) LLVM_DIR="$2"; shift 2 ;;
        --mlir-dir) MLIR_DIR="$2"; shift 2 ;;
        --toolchain-json) TOOLCHAIN_JSON="$2"; shift 2 ;;
        --build-type) BUILD_TYPE="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --no-shims) NIRQOBA_BUILD_SHIMS=OFF; shift ;;
        --clean) CLEAN=1; shift ;;
        --reconfigure) RECONFIGURE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[COMPILER] Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

fail() {
    echo "[COMPILER] ERROR: $*" >&2
    exit 1
}

info() {
    echo "[COMPILER] $*"
}

# --- Host checks -------------------------------------------------------------
if [[ "$(uname -s)" != "Linux" ]]; then
    fail "the Linux compiler must be built on Linux (this host is $(uname -s)). Run this script inside the Linux VM."
fi
command -v "${CMAKE}" >/dev/null 2>&1 || fail "cmake not found (need CMake >= 3.28)."
for tool in cc c++ ar ranlib; do
    command -v "${tool}" >/dev/null 2>&1 || fail "required tool not found on PATH: ${tool} (install build-essential or clang)."
done

# --- Locate LLVM + MLIR 23.1 SDK ---------------------------------------------
find_sdk_under_prefix() {
    local prefix="$1"
    local libdir
    for libdir in lib lib64; do
        if [[ -f "${prefix}/${libdir}/cmake/llvm/LLVMConfig.cmake" &&
              -f "${prefix}/${libdir}/cmake/mlir/MLIRConfig.cmake" ]]; then
            LLVM_DIR="${prefix}/${libdir}/cmake/llvm"
            MLIR_DIR="${prefix}/${libdir}/cmake/mlir"
            return 0
        fi
        if [[ -f "${prefix}/${libdir}/cmake/llvm/LLVMConfig.cmake" && -z "${MLIR_DIR}" ]]; then
            LLVM_DIR="${prefix}/${libdir}/cmake/llvm"
            if [[ -d "${prefix}/${libdir}/cmake/mlir" ]]; then
                MLIR_DIR="${prefix}/${libdir}/cmake/mlir"
                return 0
            fi
        fi
    done
    return 1
}

if [[ -n "${LLVM_SDK}" && -z "${LLVM_DIR}" ]]; then
    [[ -d "${LLVM_SDK}" ]] || fail "LLVM_SDK does not exist: ${LLVM_SDK}"
    find_sdk_under_prefix "${LLVM_SDK}" || true
    if [[ -z "${LLVM_DIR}" ]]; then
        # Some SDK archives unpack one directory deeper.
        candidate="$(find "${LLVM_SDK}" -maxdepth 6 -type f -path '*/lib*/cmake/llvm/LLVMConfig.cmake' 2>/dev/null | sort | tail -n 1 || true)"
        if [[ -n "${candidate}" ]]; then
            LLVM_DIR="$(dirname "${candidate}")"
            if [[ -d "$(dirname "${LLVM_DIR}")/mlir" ]]; then
                MLIR_DIR="$(dirname "${LLVM_DIR}")/mlir"
            fi
        fi
    fi
fi

if [[ -z "${LLVM_DIR}" ]]; then
    declare -a sdk_candidates=()
    for prefix in \
        "${REPO_ROOT}/toolchain/linux/llvm-23.1.4" \
        "${REPO_ROOT}/toolchain/llvm-23.1.4-linux" \
        "/opt/llvm" \
        "/usr/local" \
        "/usr"; do
        [[ -d "${prefix}" ]] && sdk_candidates+=("${prefix}")
    done
    # Prefer the newest installed system LLVM prefix that has both configs.
    declare -a llvm_prefixes=()
    for d in /usr/lib/llvm-*; do
        [[ -d "${d}" ]] || continue
        llvm_prefixes+=("${d}")
    done
    if [[ ${#llvm_prefixes[@]} -gt 0 ]]; then
        while IFS= read -r d; do
            [[ -n "${d}" ]] && sdk_candidates+=("${d}")
        done < <(printf '%s\n' "${llvm_prefixes[@]}" | sort -V -r)
    fi
    found_llvm=""
    found_mlir=""
    for prefix in $(printf '%s\n' "${sdk_candidates[@]}" | awk '!seen[$0]++'); do
        for libdir in lib lib64; do
            if [[ -f "${prefix}/${libdir}/cmake/llvm/LLVMConfig.cmake" &&
                  -f "${prefix}/${libdir}/cmake/mlir/MLIRConfig.cmake" ]]; then
                found_llvm="${prefix}/${libdir}/cmake/llvm"
                found_mlir="${prefix}/${libdir}/cmake/mlir"
                break 2
            fi
        done
    done
    LLVM_DIR="${found_llvm}"
    MLIR_DIR="${found_mlir}"
fi

if [[ -z "${LLVM_DIR}" || -z "${MLIR_DIR}" ]]; then
    cat >&2 <<'EOF'
[COMPILER] ERROR: could not locate an LLVM + MLIR 23.1 SDK with CMake configs.
           Expected .../lib/cmake/llvm/LLVMConfig.cmake and
           .../lib/cmake/mlir/MLIRConfig.cmake.

Install an SDK or point the script at one:
  build_linux_compiler.sh --llvm-sdk /path/to/llvm-23.1.4

Prebuilt portable LLVM+MLIR 23.1.4 archives (Linux x86_64 / aarch64) are
published with the portable-mlir-toolchain release 2026.10.28:
  https://github.com/munich-quantum-software/portable-mlir-toolchain/releases/download/2026.10.28/llvm-mlir_llvmorg-23.1.4_x86_64-unknown-linux-gnu_noassert.tar.zst
  https://github.com/munich-quantum-software/portable-mlir-toolchain/releases/download/2026.10.28/llvm-mlir_llvmorg-23.1.4_aarch64-unknown-linux-gnu_noassert.tar.zst
EOF
    exit 1
fi

[[ -f "${LLVM_DIR}/LLVMConfig.cmake" ]] || fail "LLVMConfig.cmake not found in LLVM_DIR=${LLVM_DIR}"
[[ -f "${MLIR_DIR}/MLIRConfig.cmake" ]] || fail "MLIRConfig.cmake not found in MLIR_DIR=${MLIR_DIR}"

THIRD_PARTY_DIR="${NIRQOBA_THIRD_PARTY_DIR:-${REPO_ROOT}/third_party}"
[[ -f "${THIRD_PARTY_DIR}/stb/stb_truetype.h" ]] || fail "third_party tree missing: ${THIRD_PARTY_DIR}"
[[ -d "${REPO_ROOT}/compiler" ]] || fail "compiler source tree missing: ${REPO_ROOT}/compiler"
[[ -d "${REPO_ROOT}/runtime" ]] || fail "runtime source tree missing: ${REPO_ROOT}/runtime"

if [[ -n "${TOOLCHAIN_JSON}" && ! -f "${TOOLCHAIN_JSON}" ]]; then
    fail "toolchain.json not found: ${TOOLCHAIN_JSON}"
fi

# --- Stage a clean Linux source tree -----------------------------------------
if [[ ${CLEAN} -eq 1 ]]; then
    info "Cleaning ${SRC_DIR} and ${CMAKE_BUILD_DIR}"
    rm -rf "${SRC_DIR}" "${CMAKE_BUILD_DIR}"
fi

info "Staging sources in ${SRC_DIR}"
rm -rf "${SRC_DIR}"
mkdir -p "${SRC_DIR}/compiler" "${SRC_DIR}/runtime" "${SRC_DIR}/cmake"

# Tracked sources shared with the Windows build.
cp -R "${REPO_ROOT}/compiler/." "${SRC_DIR}/compiler/"
cp -R "${REPO_ROOT}/runtime/." "${SRC_DIR}/runtime/"

# Linux overlays: POSIX runtime + build files, then the compiler adaptations.
cp -R "${INSTALLER_ROOT}/runtime_linux/src/." "${SRC_DIR}/runtime/src/"
cp "${INSTALLER_ROOT}/runtime_linux/CMakeLists.txt" "${SRC_DIR}/runtime/CMakeLists.txt"

cp -R "${INSTALLER_ROOT}/compiler_linux/." "${SRC_DIR}/compiler/"

# Root CMake project (runtime + compiler only) and its cmake helpers.
cp "${INSTALLER_ROOT}/build_linux/CMakeLists.txt" "${SRC_DIR}/CMakeLists.txt"
cp -R "${INSTALLER_ROOT}/build_linux/cmake/." "${SRC_DIR}/cmake/"

# Structurally verify the overlay landed where the CMake files expect it.
for required in \
    "${SRC_DIR}/CMakeLists.txt" \
    "${SRC_DIR}/runtime/CMakeLists.txt" \
    "${SRC_DIR}/runtime/src/posix_errno_win32.cpp" \
    "${SRC_DIR}/runtime/src/allocator_linux.cpp" \
    "${SRC_DIR}/compiler/CMakeLists.txt" \
    "${SRC_DIR}/compiler/lib/Driver/CompilationPipeline.cpp" \
    "${SRC_DIR}/compiler/lib/Driver/LinkerEnvironment.cpp" \
    "${SRC_DIR}/compiler/lib/Driver/ProcessRunner.cpp" \
    "${SRC_DIR}/runtime/src/sqlite_shim.cpp" \
    "${SRC_DIR}/runtime/src/font_shim.cpp"; do
    [[ -f "${required}" ]] || fail "staged source tree is incomplete: ${required}"
done

# --- Configure ---------------------------------------------------------------
GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
    GEN_ARGS=(-G Ninja)
fi

if [[ ${RECONFIGURE} -eq 1 ]]; then
    rm -rf "${CMAKE_BUILD_DIR}"
fi
mkdir -p "${CMAKE_BUILD_DIR}" "${DIST_LINUX_DIR}/bin" "${DIST_RUNTIME_DIR}"

info "Configuring (LLVM_DIR=${LLVM_DIR})"
info "Configuring (MLIR_DIR=${MLIR_DIR})"
"${CMAKE}" -S "${SRC_DIR}" -B "${CMAKE_BUILD_DIR}" \
    "${GEN_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DLLVM_DIR="${LLVM_DIR}" \
    -DMLIR_DIR="${MLIR_DIR}" \
    -DNIRQOBA_THIRD_PARTY_DIR="${THIRD_PARTY_DIR}" \
    -DNIRQOBA_BUILD_SHIMS="${NIRQOBA_BUILD_SHIMS}"

# --- Build -------------------------------------------------------------------
info "Building nirqoba + Linux runtime archives (${JOBS} jobs)"
"${CMAKE}" --build "${CMAKE_BUILD_DIR}" \
    --target nirqoba nirqoba_runtime nirqoba_runtime_debug \
    --parallel "${JOBS}"

COMPILER_OUT="${CMAKE_BUILD_DIR}/bin/nirqoba"
[[ -f "${COMPILER_OUT}" ]] || fail "build finished without producing ${COMPILER_OUT}"

# --- Publish artifacts -------------------------------------------------------
install -d "${DIST_LINUX_DIR}/bin" "${DIST_RUNTIME_DIR}"
install -m 0755 "${COMPILER_OUT}" "${DIST_LINUX_DIR}/bin/nirqoba"
install -m 0644 "${CMAKE_BUILD_DIR}/lib/libnirqoba_runtime.a" \
    "${DIST_RUNTIME_DIR}/libnirqoba_runtime.a"
install -m 0644 "${CMAKE_BUILD_DIR}/lib/libnirqoba_runtime_debug.a" \
    "${DIST_RUNTIME_DIR}/libnirqoba_runtime_debug.a"

if [[ -n "${TOOLCHAIN_JSON}" ]]; then
    install -m 0644 "${TOOLCHAIN_JSON}" "${DIST_RUNTIME_DIR}/toolchain.json"
fi

# Record the exact SDK and build configuration beside the artifacts.
{
    printf 'llvm_dir=%s\n' "${LLVM_DIR}"
    printf 'mlir_dir=%s\n' "${MLIR_DIR}"
    printf 'build_type=%s\n' "${BUILD_TYPE}"
    printf 'host_arch=%s\n' "$(uname -m)"
} > "${DIST_RUNTIME_DIR}/build-info.txt"

# --- Verify the compiler is a genuine Linux ELF ------------------------------
python3 - "${DIST_LINUX_DIR}/bin/nirqoba" <<'PY'
import struct
import sys

path = sys.argv[1]
with open(path, "rb") as f:
    header = f.read(64)
if header[:4] != b"\x7fELF":
    raise SystemExit(f"[COMPILER] ERROR: compiler output is not an ELF file: {path}")
if header[4] != 2 or header[5] != 1:
    raise SystemExit(f"[COMPILER] ERROR: compiler output is not ELF64 little-endian: {path}")
e_type, e_machine = struct.unpack_from("<HH", header, 16)
if e_type not in (2, 3):
    raise SystemExit(f"[COMPILER] ERROR: compiler output is not executable (e_type={e_type})")
arch = {62: "x86_64", 183: "aarch64"}.get(e_machine, str(e_machine))
if e_machine not in (62, 183):
    raise SystemExit(f"[COMPILER] ERROR: unsupported compiler ELF machine {e_machine}")
print(f"[COMPILER] Verified Linux ELF64 ({arch}) compiler: {path}")
PY

info "Compiler: ${DIST_LINUX_DIR}/bin/nirqoba"
info "Runtime:  ${DIST_RUNTIME_DIR}/libnirqoba_runtime.a"
info "Runtime:  ${DIST_RUNTIME_DIR}/libnirqoba_runtime_debug.a"
info "Next: make -C linux_installer package"
