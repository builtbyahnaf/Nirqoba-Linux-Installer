#!/usr/bin/env bash
# Run all linux_installer tests: Python tooling tests + C++ engine self-test.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALLER_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON="${PYTHON:-python3}"
if ! command -v "${PYTHON}" >/dev/null 2>&1; then
    PYTHON=python
fi

echo "== Tooling tests (Python) =="
"${PYTHON}" -m unittest discover -s "${SCRIPT_DIR}" -p "test_*.py" -v

if [[ "$(uname -s)" == "Linux" ]]; then
    echo "== Engine self-test (C++) =="
    BUILD_DIR="${INSTALLER_ROOT}/build"
    mkdir -p "${BUILD_DIR}"
    CXX="${CXX:-g++}"
    "${CXX}" -std=c++17 -O2 -Wall -Wextra -I "${INSTALLER_ROOT}/src" \
        "${SCRIPT_DIR}/engine_selftest.cpp" \
        "${INSTALLER_ROOT}/src/installer_engine.cpp" \
        "${INSTALLER_ROOT}/src/installer_sanity.cpp" \
        -o "${BUILD_DIR}/engine_selftest"
    "${BUILD_DIR}/engine_selftest"
else
    echo "== Engine self-test skipped (requires Linux; compile/run on Linux) =="
fi
