# NirqobaLLVMTargets.cmake (Linux build overlay)
# Convenience wrappers around LLVM/MLIR CMake helpers and the Linux default
# target triple.

cmake_minimum_required(VERSION 3.28)

function(nirqoba_llvm_components result_var)
  llvm_map_components_to_libnames(_libs ${ARGN})
  set(${result_var} ${_libs} PARENT_SCOPE)
endfunction()

if(NOT DEFINED NIRQOBA_DEFAULT_TARGET_TRIPLE)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)")
      set(_nirqoba_default_triple "aarch64-unknown-linux-gnu")
    else()
      set(_nirqoba_default_triple "x86_64-unknown-linux-gnu")
    endif()
  else()
    set(_nirqoba_default_triple "x86_64-unknown-linux-gnu")
  endif()
  set(NIRQOBA_DEFAULT_TARGET_TRIPLE "${_nirqoba_default_triple}"
      CACHE STRING "Default LLVM target triple for the Nirqoba compiler")
endif()
