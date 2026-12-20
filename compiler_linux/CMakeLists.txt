# compiler/CMakeLists.txt (Linux build overlay)
# Builds the Nirqoba compiler library and the `nirqoba` driver executable.

cmake_minimum_required(VERSION 3.28)

# ---------------------------------------------------------------------------
# TableGen: generate C++ from the nrq dialect definition
# ---------------------------------------------------------------------------
set(LLVM_TARGET_DEFINITIONS include/nirqoba/Lowering/NrqOps.td)
set(NRQ_TABLEGEN_SUBDIR include/nirqoba/Lowering)

mlir_tablegen(${NRQ_TABLEGEN_SUBDIR}/NrqDialect.h.inc   -gen-dialect-decls)
mlir_tablegen(${NRQ_TABLEGEN_SUBDIR}/NrqDialect.cpp.inc -gen-dialect-defs)
mlir_tablegen(${NRQ_TABLEGEN_SUBDIR}/NrqOps.h.inc       -gen-op-decls)
mlir_tablegen(${NRQ_TABLEGEN_SUBDIR}/NrqOps.cpp.inc     -gen-op-defs)

add_public_tablegen_target(NrqDialectTableGen)

# ---------------------------------------------------------------------------
# Compiler library
# ---------------------------------------------------------------------------
find_package(Threads REQUIRED)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)")
  set(NIRQOBA_LLVM_TARGET_COMPONENTS
    aarch64codegen aarch64asmparser aarch64desc aarch64info)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)")
  set(NIRQOBA_LLVM_TARGET_COMPONENTS
    x86codegen x86asmparser x86desc x86info)
else()
  message(FATAL_ERROR
    "Unsupported Linux host processor '${CMAKE_SYSTEM_PROCESSOR}' for the "
    "Nirqoba compiler build (supported: x86_64, aarch64)")
endif()

nirqoba_llvm_components(NIRQOBA_LLVM_LIBS
  core support target passes ipo ${NIRQOBA_LLVM_TARGET_COMPONENTS}
)

set(NIRQOBA_MLIR_LIBS
  MLIRAnalysis
  MLIRBuiltinToLLVMIRTranslation
  MLIRDialect
  MLIRFuncDialect
  MLIRFuncToLLVM
  MLIRIR
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRLLVMIRTransforms
  MLIRLLVMToLLVMIRTranslation
  MLIRParser
  MLIRPass
  MLIRReconcileUnrealizedCasts
  MLIRSupport
  MLIRTargetLLVMIRExport
  MLIRTransforms
)

add_library(nirqoba_compiler_lib STATIC
  # Common
  lib/Common/Type.cpp

  # Diagnostics
  lib/Diagnostics/DiagnosticEngine.cpp
  lib/Diagnostics/DiagnosticRenderer.cpp

  # Frontend
  lib/Frontend/SourceFile.cpp
  lib/Frontend/Token.cpp
  lib/Frontend/Lexer.cpp
  lib/Frontend/AstPrinter.cpp
  lib/Frontend/Parser.cpp

  # Sema
  lib/Sema/SymbolTable.cpp
  lib/Sema/GenericInstantiation.cpp
  lib/Sema/TypeChecker.cpp

  # TIR
  lib/TIR/IR.cpp
  lib/TIR/Builder.cpp
  lib/TIR/Printing.cpp
  lib/TIR/BorrowFlow.cpp
  lib/TIR/LifetimeAnalysis.cpp
  lib/TIR/Verifier.cpp

  # Lowering (nrq dialect + TIR->MLIR + passes)
  lib/Lowering/DataLayout.cpp
  lib/Lowering/NrqDialect.cpp
  lib/Lowering/NrqToLLVMPass.cpp
  lib/Lowering/PassPipeline.cpp
  lib/Lowering/TirToMlir.cpp

  # Backend
  lib/Backend/LLVMEmitter.cpp
  lib/Backend/ObjectEmitter.cpp
  lib/Backend/Optimization.cpp
  lib/Backend/TargetInfo.cpp

  # Project graph and manifest
  lib/Project/Manifest.cpp
  lib/Project/ProjectGraph.cpp

  # Driver
  lib/Driver/LinkerEnvironment.cpp
  lib/Driver/ProcessRunner.cpp
  lib/Driver/CompilationPipeline.cpp
  lib/Driver/ModuleResolver.cpp
  lib/Driver/TemporaryArtifact.cpp

  # CLI
  lib/CLI/Driver.cpp
)

add_dependencies(nirqoba_compiler_lib NrqDialectTableGen)

target_include_directories(nirqoba_compiler_lib
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_BINARY_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../runtime/include"
)

target_link_libraries(nirqoba_compiler_lib
  PUBLIC
    ${NIRQOBA_MLIR_LIBS}
    ${NIRQOBA_LLVM_LIBS}
    Threads::Threads
    ${CMAKE_DL_LIBS}
    m
)

if(DEFINED LLVM_SYSTEM_LIBS)
  target_link_libraries(nirqoba_compiler_lib PUBLIC ${LLVM_SYSTEM_LIBS})
endif()

set_property(TARGET nirqoba_compiler_lib PROPERTY CXX_STANDARD 20)
set_property(TARGET nirqoba_compiler_lib PROPERTY CXX_STANDARD_REQUIRED ON)
set_property(TARGET nirqoba_compiler_lib PROPERTY POSITION_INDEPENDENT_CODE ON)
nirqoba_set_target_warnings(nirqoba_compiler_lib)

# ---------------------------------------------------------------------------
# Driver executable
# ---------------------------------------------------------------------------
add_executable(nirqoba tools/nirqoba/main.cpp)

set_property(TARGET nirqoba PROPERTY CXX_STANDARD 20)
set_property(TARGET nirqoba PROPERTY CXX_STANDARD_REQUIRED ON)
set_property(TARGET nirqoba PROPERTY POSITION_INDEPENDENT_CODE ON)
nirqoba_set_target_warnings(nirqoba)

target_link_libraries(nirqoba
  PRIVATE
    nirqoba_compiler_lib
    nirqoba_runtime
)

set_target_properties(nirqoba PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
