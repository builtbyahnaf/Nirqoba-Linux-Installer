# Runtime static libraries (Linux / POSIX)
#
# Builds the same two runtime configurations as the Windows tree from one
# source list:
#
#   nirqoba_runtime        production path, linked by default
#   nirqoba_runtime_debug  development path, selected by --debug-enabled
#
# The Linux sources implement the runtime's Win32-shaped C ABI contracts on
# POSIX primitives (mmap, pthread, fork/exec, openat/renameat2, ...), mapping
# errno failures back to the shared numeric error codes expected by lib/std.
# Archive names are the GNU convention: libnirqoba_runtime.a and
# libnirqoba_runtime_debug.a.

cmake_minimum_required(VERSION 3.28)

find_package(Threads REQUIRED)

if(NOT DEFINED NIRQOBA_THIRD_PARTY_DIR)
  set(NIRQOBA_THIRD_PARTY_DIR "${CMAKE_SOURCE_DIR}/../third_party")
endif()
option(NIRQOBA_BUILD_SHIMS
  "Build the opt-in sqlite/image/audio/font static shims on Linux" ON)

set(NIRQOBA_RUNTIME_SOURCES
  # Linux POSIX platform layer
  src/posix_errno_win32.h
  src/posix_errno_win32.cpp
  src/win32_errors_linux.h
  src/string_linux.cpp
  src/sync_linux.cpp
  src/allocator_linux.cpp
  src/runtime_buffers.h
  src/runtime_buffers_linux.cpp
  src/gc_linux.cpp
  src/fatal_linux.cpp
  src/time_linux.cpp
  src/io_linux.cpp
  src/env_linux.cpp
  src/args_linux.cpp
  src/mapping_linux.cpp
  src/system_linux.cpp
  src/file_linux.cpp
  src/glob_linux.cpp
  src/process_linux.cpp
  src/fs_linux.cpp
  src/gc_debug_linux.cpp
  src/gc_debug_internal.h
  src/slot_index.h
  src/runtime_shutdown.h
  src/runtime_config.h
  # Portable sources shared with the Windows runtime
  src/runtime_version.cpp
  src/runtime_abi.cpp
  src/math.cpp
  src/array.cpp
  src/ffi.cpp
  src/scheduler.cpp
  src/channel.cpp
  src/async_sync.cpp
  src/alloc_hint.cpp
)

function(nirqoba_add_runtime_target target)
  cmake_parse_arguments(ARG "DEBUG" "" "" ${ARGN})
  add_library(${target} STATIC ${NIRQOBA_RUNTIME_SOURCES})
  set_property(TARGET ${target} PROPERTY CXX_STANDARD 20)
  set_property(TARGET ${target} PROPERTY CXX_STANDARD_REQUIRED ON)
  set_property(TARGET ${target} PROPERTY POSITION_INDEPENDENT_CODE ON)
  target_include_directories(${target}
    PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
  )
  if(ARG_DEBUG)
    target_compile_definitions(${target} PUBLIC NRQ_RUNTIME_DEBUG_ENABLED=1)
  else()
    target_compile_definitions(${target} PUBLIC NRQ_RUNTIME_DEBUG_ENABLED=0)
  endif()
  target_link_libraries(${target} PUBLIC Threads::Threads ${CMAKE_DL_LIBS} m)
  nirqoba_set_target_warnings(${target})
  set_target_properties(${target} PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  )
endfunction()

nirqoba_add_runtime_target(nirqoba_runtime)
nirqoba_add_runtime_target(nirqoba_runtime_debug DEBUG)

# ---------------------------------------------------------------------------
# Opt-in static libraries (zero bloat in the base runtime archives)
# ---------------------------------------------------------------------------
if(NIRQOBA_BUILD_SHIMS)
  add_library(nirqoba_sqlite STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sqlite_shim.cpp"
    "${NIRQOBA_THIRD_PARTY_DIR}/sqlite/sqlite3.c"
  )
  set_property(TARGET nirqoba_sqlite PROPERTY CXX_STANDARD 20)
  set_property(TARGET nirqoba_sqlite PROPERTY CXX_STANDARD_REQUIRED ON)
  set_property(TARGET nirqoba_sqlite PROPERTY POSITION_INDEPENDENT_CODE ON)
  target_include_directories(nirqoba_sqlite
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${NIRQOBA_THIRD_PARTY_DIR}/sqlite"
  )
  target_compile_definitions(nirqoba_sqlite PRIVATE
    SQLITE_THREADSAFE=1
    SQLITE_ENABLE_FTS5
    SQLITE_ENABLE_JSON1
    SQLITE_DQS=0
  )
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(
      "${NIRQOBA_THIRD_PARTY_DIR}/sqlite/sqlite3.c"
      PROPERTIES COMPILE_OPTIONS "-w"
    )
  endif()
  target_link_libraries(nirqoba_sqlite PUBLIC Threads::Threads ${CMAKE_DL_LIBS} m)
  set_target_properties(nirqoba_sqlite PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  )

  add_library(nirqoba_image STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/image_shim.cpp"
  )
  set_property(TARGET nirqoba_image PROPERTY CXX_STANDARD 20)
  set_property(TARGET nirqoba_image PROPERTY CXX_STANDARD_REQUIRED ON)
  set_property(TARGET nirqoba_image PROPERTY POSITION_INDEPENDENT_CODE ON)
  target_include_directories(nirqoba_image
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${NIRQOBA_THIRD_PARTY_DIR}/stb"
  )
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(
      "${CMAKE_CURRENT_SOURCE_DIR}/src/image_shim.cpp"
      PROPERTIES COMPILE_OPTIONS "-w"
    )
  endif()
  set_target_properties(nirqoba_image PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  )

  add_library(nirqoba_audio STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/audio_shim.cpp"
  )
  set_property(TARGET nirqoba_audio PROPERTY CXX_STANDARD 20)
  set_property(TARGET nirqoba_audio PROPERTY CXX_STANDARD_REQUIRED ON)
  set_property(TARGET nirqoba_audio PROPERTY POSITION_INDEPENDENT_CODE ON)
  target_include_directories(nirqoba_audio
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${NIRQOBA_THIRD_PARTY_DIR}/miniaudio"
  )
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(
      "${CMAKE_CURRENT_SOURCE_DIR}/src/audio_shim.cpp"
      PROPERTIES COMPILE_OPTIONS "-w"
    )
  endif()
  target_link_libraries(nirqoba_audio PUBLIC Threads::Threads ${CMAKE_DL_LIBS} m)
  set_target_properties(nirqoba_audio PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  )

  add_library(nirqoba_font STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/font_shim.cpp"
  )
  set_property(TARGET nirqoba_font PROPERTY CXX_STANDARD 20)
  set_property(TARGET nirqoba_font PROPERTY CXX_STANDARD_REQUIRED ON)
  set_property(TARGET nirqoba_font PROPERTY POSITION_INDEPENDENT_CODE ON)
  target_include_directories(nirqoba_font
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${NIRQOBA_THIRD_PARTY_DIR}/stb"
  )
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(
      "${CMAKE_CURRENT_SOURCE_DIR}/src/font_shim.cpp"
      PROPERTIES COMPILE_OPTIONS "-w"
    )
  endif()
  target_link_libraries(nirqoba_font PUBLIC m)
  set_target_properties(nirqoba_font PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  )
endif()
