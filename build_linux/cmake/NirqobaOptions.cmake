# NirqobaOptions.cmake (Linux build overlay)
# GCC/Clang warning flags, install layout helpers, and project-wide options.

cmake_minimum_required(VERSION 3.28)

option(NIRQOBA_WERROR
  "Treat every compiler warning as an error (recommended for CI, optional locally)"
  OFF)

option(NIRQOBA_ENABLE_ASSERTS
  "Enable Nirqoba's own ASSERT() macros independent of MLIR assertions"
  OFF)

set(NIRQOBA_GNU_WARNING_FLAGS
  -Wall
  -Wextra
  -Wno-unused-parameter
  -Wno-missing-field-initializers
)

if(NIRQOBA_WERROR)
  list(APPEND NIRQOBA_GNU_WARNING_FLAGS -Werror)
endif()

# ---------------------------------------------------------------------------
# Install layout
# ---------------------------------------------------------------------------
set(CMAKE_INSTALL_BINDIR     "bin"     CACHE STRING "")
set(CMAKE_INSTALL_LIBDIR     "lib"     CACHE STRING "")
set(CMAKE_INSTALL_INCLUDEDIR "include" CACHE STRING "")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
function(nirqoba_set_target_warnings target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE ${NIRQOBA_GNU_WARNING_FLAGS})
  endif()
endfunction()

function(nirqoba_add_library target)
  cmake_parse_arguments(ARG "" "" "SOURCES;HEADERS;DEPENDS" ${ARGN})
  add_library(${target} STATIC ${ARG_SOURCES} ${ARG_HEADERS})
  set_property(TARGET ${target} PROPERTY CXX_STANDARD 20)
  set_property(TARGET ${target} PROPERTY CXX_STANDARD_REQUIRED ON)
  nirqoba_set_target_warnings(${target})
  if(ARG_DEPENDS)
    target_link_libraries(${target} PUBLIC ${ARG_DEPENDS})
  endif()
endfunction()
