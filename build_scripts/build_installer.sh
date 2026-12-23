#!/usr/bin/env bash
# =============================================================================
# Nirqoba Linux Installer - Build the native X11 + Cairo installer
# Requires: C++17 compiler (g++ or clang++), pkg-config, cairo, x11, python3.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALLER_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${INSTALLER_ROOT}/build}"
DIST_DIR="${DIST_DIR:-${INSTALLER_ROOT}/dist}"

CXX="${CXX:-g++}"
CC="${CC:-cc}"
PKG_CONFIG="${PKG_CONFIG:-pkg-config}"
PYTHON="${PYTHON:-python3}"
JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)}"

CFLAGS_EXTRA="${CFLAGS_EXTRA:-}"
LDFLAGS_EXTRA="${LDFLAGS_EXTRA:-}"

if ! command -v "${PYTHON}" >/dev/null 2>&1; then
    if command -v python >/dev/null 2>&1; then
        PYTHON=python
    else
        echo "[BUILD] ERROR: python3 not found." >&2
        exit 1
    fi
fi

if ! command -v "${PKG_CONFIG}" >/dev/null 2>&1; then
    echo "[BUILD] ERROR: pkg-config not found. Install pkg-config, libcairo2-dev and libx11-dev." >&2
    exit 1
fi

CAIRO_CFLAGS="$("${PKG_CONFIG}" --cflags cairo)"
CAIRO_LIBS="$("${PKG_CONFIG}" --libs cairo)"
X11_CFLAGS="$("${PKG_CONFIG}" --cflags x11)"
X11_LIBS="$("${PKG_CONFIG}" --libs x11)"

echo "[BUILD] Using ${CXX}"
"${CXX}" --version | head -n 1

GEN_DIR="${BUILD_DIR}/generated"
OBJ_DIR="${BUILD_DIR}/obj"
mkdir -p "${GEN_DIR}" "${OBJ_DIR}" "${DIST_DIR}"

# --- 1. Embed assets ---------------------------------------------------------
"${PYTHON}" "${SCRIPT_DIR}/embed_assets.py" "${INSTALLER_ROOT}/assets" "${GEN_DIR}"

# --- 2. Compile --------------------------------------------------------------
COMMON_FLAGS=(
    -std=c++17
    -O2
    -fno-exceptions
    -fno-rtti
    -Wall
    -Wextra
    -Wno-unused-parameter
    -pthread
    -I "${INSTALLER_ROOT}/src"
    -I "${GEN_DIR}"
    -I "${INSTALLER_ROOT}/third_party/stb"
    ${CAIRO_CFLAGS}
    ${X11_CFLAGS}
    ${CFLAGS_EXTRA}
)

# stb_truetype and the generated asset translation unit are large; compile the
# rest with strict warnings and these with warnings quieted.
UNITS=(
    installer_main.cpp
    installer_engine.cpp
    installer_sanity.cpp
    payload_reader.cpp
    text_renderer.cpp
    embedded_assets.cpp
)

PIDS=()
for unit in "${UNITS[@]}"; do
    if [[ "${unit}" == "embedded_assets.cpp" ]]; then
        src="${GEN_DIR}/${unit}"
        extra=(-w)
    else
        src="${INSTALLER_ROOT}/src/${unit}"
        extra=()
    fi
    obj="${OBJ_DIR}/${unit%.cpp}.o"
    echo "[BUILD] Compiling ${unit}"
    "${CXX}" "${COMMON_FLAGS[@]}" "${extra[@]}" -c "${src}" -o "${obj}" &
    PIDS+=("$!")
    if [[ ${#PIDS[@]} -ge ${JOBS} ]]; then
        wait "${PIDS[0]}" || exit 1
        PIDS=("${PIDS[@]:1}")
    fi
done
for pid in "${PIDS[@]}"; do
    wait "${pid}" || exit 1
done

# --- 3. Link -----------------------------------------------------------------
OUT_BIN="${BUILD_DIR}/NirqobaSetup"
echo "[BUILD] Linking ${OUT_BIN}"
"${CXX}" -pthread \
    "${OBJ_DIR}/installer_main.o" \
    "${OBJ_DIR}/installer_engine.o" \
    "${OBJ_DIR}/installer_sanity.o" \
    "${OBJ_DIR}/payload_reader.o" \
    "${OBJ_DIR}/text_renderer.o" \
    "${OBJ_DIR}/embedded_assets.o" \
    ${CAIRO_LIBS} ${X11_LIBS} -lm ${LDFLAGS_EXTRA} \
    -o "${OUT_BIN}"

install -m 0755 "${OUT_BIN}" "${DIST_DIR}/NirqobaSetup"
echo "[BUILD] Built ${DIST_DIR}/NirqobaSetup ($(stat -c '%s' "${DIST_DIR}/NirqobaSetup" 2>/dev/null || stat -f '%z' "${DIST_DIR}/NirqobaSetup") bytes)"
