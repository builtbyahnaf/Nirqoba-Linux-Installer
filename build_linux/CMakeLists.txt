cmake_minimum_required(VERSION 3.28)

# Linux-native Nirqoba compiler + runtime build. This staged source tree is
# assembled by linux_installer/build_scripts/build_linux_compiler.sh from the
# tracked compiler/runtime sources and the Linux overlays, so the Windows
# project files stay untouched and the Windows build remains authoritative.

project(nirqoba VERSION 0.431.0 LANGUAGES C CXX)

set(NIRQOBA_VERSION_LABEL "1.014-beta")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(NirqobaOptions)
include(NirqobaLLVMTargets)

if(NOT DEFINED NIRQOBA_THIRD_PARTY_DIR)
  # Default for the staged layout built by build_linux_compiler.sh:
  #   <repo>/linux_installer/build/linux-compiler/src  ->  <repo>/third_party
  get_filename_component(_nirqoba_staged_root
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
  set(NIRQOBA_THIRD_PARTY_DIR
      "${_nirqoba_staged_root}/third_party" CACHE PATH
      "Repository root containing third_party/ (sqlite, miniaudio, stb)")
endif()
if(NOT EXISTS "${NIRQOBA_THIRD_PARTY_DIR}/stb/stb_truetype.h")
  message(FATAL_ERROR
    "NIRQOBA_THIRD_PARTY_DIR='${NIRQOBA_THIRD_PARTY_DIR}' does not contain "
    "the Nirqoba third_party tree (stb, sqlite, miniaudio). Pass "
    "-DNIRQOBA_THIRD_PARTY_DIR=<repo>/third_party.")
endif()

# POSIX/Linux declarations (pipe2, renameat2, MADV_DONTNEED, readlink, ...).
add_compile_definitions(_GNU_SOURCE)

# ---------------------------------------------------------------------------
# LLVM / MLIR SDK
# ---------------------------------------------------------------------------
find_package(LLVM "23.1" REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)

message(STATUS "LLVM ${LLVM_PACKAGE_VERSION} found at ${LLVM_DIR}")
message(STATUS "MLIR found at ${MLIR_DIR}")

list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

add_definitions(${LLVM_DEFINITIONS})

include_directories(SYSTEM
  ${LLVM_INCLUDE_DIRS}
  ${MLIR_INCLUDE_DIRS}
)

# ---------------------------------------------------------------------------
# Generated Version.h
# ---------------------------------------------------------------------------
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/compiler/include/nirqoba/Version.h.in"
  "${CMAKE_CURRENT_BINARY_DIR}/include/nirqoba/Version.h"
  @ONLY
)
include_directories("${CMAKE_CURRENT_BINARY_DIR}/include")

# ---------------------------------------------------------------------------
# Linux runtime + compiler
# ---------------------------------------------------------------------------
add_subdirectory(runtime)
add_subdirectory(compiler)
