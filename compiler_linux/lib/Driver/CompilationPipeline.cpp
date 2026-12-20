// Driver/CompilationPipeline.cpp (Linux / POSIX overlay)
//
// Same pipeline as the Windows driver, with three platform substitutions:
// the executable directory comes from /proc/self/exe, the runtime archives are
// GNU-named `libnirqoba_runtime*.a`, and the final link runs the system C++
// driver (c++ / g++) against the host linker instead of lld-link/MSVC.

#include "nirqoba/Driver/CompilationPipeline.h"
#include "nirqoba/Lowering/TirToMlir.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"

#include "nirqoba/Backend/LLVMEmitter.h"
#include "nirqoba/Backend/ObjectEmitter.h"
#include "nirqoba/Backend/TargetInfo.h"
#include "nirqoba/Diagnostics/Diagnostic.h"
#include "nirqoba/Lowering/DataLayout.h"
#include "nirqoba/Diagnostics/DiagnosticRenderer.h"
#include "nirqoba/Driver/LinkerEnvironment.h"
#include "nirqoba/Driver/ModuleResolver.h"
#include "nirqoba/Driver/ProcessRunner.h"
#include "nirqoba/Frontend/AstPrinter.h"
#include "nirqoba/Lowering/PassPipeline.h"
#include "nirqoba/Lowering/RegisterDialects.h"
#include "nirqoba/Lowering/TirToMlir.h"
#include "nirqoba/Sema/TypeChecker.h"
#include "nirqoba/TIR/Builder.h"
#include "nirqoba/TIR/Printing.h"
#include "nirqoba/TIR/Verifier.h"

namespace nirq {
using namespace std;
namespace {

namespace fs = filesystem;

bool file_exists(const string& path) {
  ifstream f(path);
  return f.good();
}

string get_executable_dir() {
  char buffer[4096] = {};
  const ssize_t length = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (length <= 0) return ".";
  string path(buffer, static_cast<size_t>(length));
  const size_t sep = path.find_last_of('/');
  if (sep == string::npos) return ".";
  if (sep == 0) return "/";
  return path.substr(0, sep);
}

// The runtime is built in two configurations from one source list; the compiler
// chooses between them at link time. Nothing is decided at run time, so the
// production binary contains no branch, counter or symbol for the development
// instrumentation. The file name, the ABI symbol the module requires and the
// lowering's instrumentation all come from the same RuntimeConfiguration, so a
// build cannot pick one without the others.
string locate_runtime_lib(const string& file_name) {
  const string exe_dir = get_executable_dir();
  const vector<string> candidates = {
      exe_dir + "/" + file_name,
      exe_dir + "/../lib/" + file_name,
      exe_dir + "/../runtime/" + file_name,
      // Development layout produced by build_linux_compiler.sh:
      // dist/linux/bin/nirqoba + dist/linux-runtime/*.a.
      exe_dir + "/../linux-runtime/" + file_name,
      exe_dir + "/lib/" + file_name,
      "lib/" + file_name,
      "build/linux/lib/" + file_name,
      file_name,
  };

  for (const auto& path : candidates) {
    if (file_exists(path)) return path;
  }
  return {};
}

bool looks_like_llvm_lib_dir(const fs::path& dir) {
  std::error_code ec;
  return fs::is_directory(dir, ec) &&
         (fs::exists(dir / "libLLVM.so", ec) ||
          fs::exists(dir / "libLLVM-23.so", ec) ||
          fs::exists(dir / "libLLVMCore.a", ec));
}

// Finds the LLVM profile runtime archive for `--pgo-generate`. On Linux the
// runtime is a compiler-rt archive named libclang_rt.profile-<arch>.a inside a
// clang resource directory (`<toolchain>/lib/clang/<version>/lib/<os>`), in the
// system clang installation, or in the LLVM SDK's lib/clang tree. NIRQOBA_
// PROFILE_RUNTIME can point at an explicit archive.
string locate_profile_runtime_lib() {
  if (const char* explicit_path = std::getenv("NIRQOBA_PROFILE_RUNTIME");
      explicit_path != nullptr && explicit_path[0] != '\0') {
    if (file_exists(explicit_path)) return explicit_path;
    return {};
  }

#if defined(__aarch64__)
  const char* arch = "aarch64";
#elif defined(__x86_64__)
  const char* arch = "x86_64";
#else
  const char* arch = "x86_64";
#endif
  const string archive_name = string("libclang_rt.profile-") + arch + ".a";

  vector<fs::path> clang_roots;
  const fs::path exe_dir = get_executable_dir();
  clang_roots.push_back(exe_dir / ".." / ".." / "toolchain");
  clang_roots.push_back(exe_dir / ".." / "lib");
  clang_roots.push_back(fs::path("toolchain"));
  // Standard Linux clang installations (resource dirs under /usr/lib/clang
  // and /usr/lib/llvm-*/lib/clang).
  clang_roots.push_back(fs::path("/usr/lib/clang"));
  for (const char* pattern_root : {"/usr/lib", "/usr/local/lib"}) {
    std::error_code ec;
    for (const fs::directory_entry& entry :
         fs::directory_iterator(pattern_root, ec)) {
      if (!entry.is_directory(ec)) continue;
      const string name = entry.path().filename().string();
      if (name.rfind("llvm-", 0) == 0)
        clang_roots.push_back(entry.path() / "lib" / "clang");
    }
  }

  for (const fs::path& root : clang_roots) {
    std::error_code ec;
    if (!fs::is_directory(root, ec)) continue;
    // Either `<root>/<version>/lib/<os>/<archive>` (standard resource dir)
    // or `<root>/lib/<os>/<archive>` when the root is already a clang dir.
    const fs::path direct_linux = root / "lib" / "linux" / archive_name;
    if (fs::exists(direct_linux, ec)) return direct_linux.string();
    for (const fs::directory_entry& version :
         fs::directory_iterator(root, ec)) {
      if (!version.is_directory(ec)) continue;
      const fs::path library =
          version.path() / "lib" / "linux" / archive_name;
      if (fs::exists(library, ec)) return library.string();
      const fs::path library_alias =
          version.path() / "lib" / "linux" /
          (string("libclang_rt.profile-") + arch + ".a");
      if (fs::exists(library_alias, ec)) return library_alias.string();
    }
  }

  // Fall back to an archive shipped beside libLLVM inside a toolchain dir.
  for (const fs::path& root : clang_roots) {
    std::error_code ec;
    if (!fs::is_directory(root, ec)) continue;
    if (looks_like_llvm_lib_dir(root) &&
        fs::exists(root / archive_name, ec))
      return (root / archive_name).string();
  }
  return {};
}

bool ends_with(string_view str, string_view suffix) {
  return str.size() >= suffix.size() &&
         str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// The entry module is the one that defines `main`. Its functions keep bare
// symbol names; every other module qualifies them as `module.name`.
bool defines_main(const ModuleUnit& unit) {
  if (!unit.ast) return false;
  for (const auto& function : unit.ast->functions()) {
    if (function->name() == "main") return true;
  }
  return false;
}

// Renders every diagnostic with the source file it belongs to and returns the
// exit code the driver should report for a compilation failure. Debug builds
// (`--debug-enabled`) render relocatable Rust-style diagnostics with fix hints;
// release builds keep the compact zero-overhead renderer.
DiagnosticRenderOptions render_options_for(const PipelineOptions& options) {
  DiagnosticRenderOptions render_opts;
  render_opts.debug_style =
      options.emit_debug_info || is_development(options.runtime_configuration);
  return render_opts;
}

int fail_with(const DiagnosticEngine& diagnostics,
              const vector<const SourceFile*>& sources,
              const PipelineOptions& options) {
  render_diagnostics(diagnostics, sources, render_options_for(options));
  return 1;
}

}  // namespace

int run_pipeline(const PipelineOptions& options,
                 DiagnosticEngine& diagnostics) {
  const vector<const SourceFile*> no_sources;

  if (options.source_paths.empty()) {
    diagnostics.error(diag::kMissingSourceFile, SourceLocation{},
                      "no source file was given to the compiler");
    render_diagnostics(diagnostics, no_sources, render_options_for(options));
    return 2;
  }

  // Step 1: validate the extension and readability of every root file before
  // resolution starts, so a typo is reported as an input error (exit 3) rather
  // than as a mystery about a module that "cannot be found".
  for (const string& path : options.source_paths) {
    if (!ends_with(path, ".nrqba")) {
      diagnostics.error(diag::kInvalidSourceExtension, SourceLocation{},
                        "source file '" + path +
                            "' must have extension '.nrqba' (ADR 0002)");
      render_diagnostics(diagnostics, no_sources, render_options_for(options));
      return 1;
    }
    ifstream probe(path);
    if (!probe.good()) {
      diagnostics.error(diag::kMissingSourceFile, SourceLocation{},
                        "cannot open source file '" + path + "'");
      render_diagnostics(diagnostics, no_sources, render_options_for(options));
      return 3;  // Exit code 3: input I/O error
    }
  }

  // Step 2: build the module graph. The resolver parses every reachable file,
  // reports cycles and missing modules, and returns the modules in dependency
  // order so a consumer is always checked after the module it imports.
  vector<fs::path> root_paths;
  root_paths.reserve(options.source_paths.size());
  for (const string& path : options.source_paths) {
    root_paths.emplace_back(path);
  }

  vector<fs::path> search_paths;
  search_paths.reserve(options.module_search_paths.size());
  for (const string& path : options.module_search_paths) {
    search_paths.emplace_back(path);
  }

  // The standard library lives beside the program: walk up from each root source
  // until a `lib/std` directory is found. Its modules resolve by their own file
  // name, so `import result;` finds lib/std/result.nrqba and `import list;` finds
  // lib/std/collections/list.nrqba, whether the program is a test fixture or a
  // project with its own copy of the library.
  for (const fs::path& root : root_paths) {
    std::error_code walk_error;
    fs::path directory = fs::absolute(root, walk_error).parent_path();
    for (int depth = 0; depth < 8 && !directory.empty(); ++depth) {
      const fs::path std_directory = directory / "lib" / "std";
      if (fs::is_directory(std_directory)) {
        search_paths.push_back(std_directory);
        search_paths.push_back(std_directory / "collections");
        const fs::path win32_directory = directory / "lib" / "win32";
        if (fs::is_directory(win32_directory))
          search_paths.push_back(win32_directory);
        const fs::path vulkan_directory = directory / "lib" / "vulkan";
        if (fs::is_directory(vulkan_directory))
          search_paths.push_back(vulkan_directory);
        const fs::path sqlite_directory = directory / "lib" / "sqlite";
        if (fs::is_directory(sqlite_directory))
          search_paths.push_back(sqlite_directory);
        const fs::path image_directory = std_directory / "image";
        if (fs::is_directory(image_directory))
          search_paths.push_back(image_directory);
        const fs::path font_directory = std_directory / "font";
        if (fs::is_directory(font_directory))
          search_paths.push_back(font_directory);
        const fs::path audio_directory = directory / "lib" / "audio";
        if (fs::is_directory(audio_directory))
          search_paths.push_back(audio_directory);
        search_paths.push_back(directory / "lib");
        break;
      }
      const fs::path parent = directory.parent_path();
      if (parent == directory) break;
      directory = parent;
    }
  }

  // Fallback to the standard library bundled beside the compiler binary
  // (e.g. `<install_root>/bin/nirqoba` -> `<install_root>/lib/std`).
  {
    const fs::path exe_dir = get_executable_dir();
    const fs::path bundled_roots[] = {
        exe_dir / ".." / "lib",
        exe_dir / ".." / ".." / "lib",
    };
    for (const fs::path& lib_dir : bundled_roots) {
      std::error_code ec;
      const fs::path std_dir = lib_dir / "std";
      if (fs::is_directory(std_dir, ec)) {
        search_paths.push_back(std_dir);
        search_paths.push_back(std_dir / "collections");
        const fs::path win32_dir = lib_dir / "win32";
        if (fs::is_directory(win32_dir, ec))
          search_paths.push_back(win32_dir);
        const fs::path vulkan_dir = lib_dir / "vulkan";
        if (fs::is_directory(vulkan_dir, ec))
          search_paths.push_back(vulkan_dir);
        const fs::path sqlite_dir = lib_dir / "sqlite";
        if (fs::is_directory(sqlite_dir, ec))
          search_paths.push_back(sqlite_dir);
        const fs::path image_dir = std_dir / "image";
        if (fs::is_directory(image_dir, ec))
          search_paths.push_back(image_dir);
        const fs::path font_dir = std_dir / "font";
        if (fs::is_directory(font_dir, ec))
          search_paths.push_back(font_dir);
        const fs::path audio_dir = lib_dir / "audio";
        if (fs::is_directory(audio_dir, ec))
          search_paths.push_back(audio_dir);
        search_paths.push_back(lib_dir);
        break;
      }
    }
  }

  ModuleResolver resolver(diagnostics, move(search_paths));
  // A project's named modules are resolved before any directory is searched,
  // so a path dependency's library is found by the name its manifest gave it.
  for (const ModuleMapping& mapping : options.module_mappings)
    resolver.add_module_mapping(mapping.name, mapping.path);
  vector<unique_ptr<ModuleUnit>> units = resolver.resolve(root_paths);

  vector<const SourceFile*> sources;
  sources.reserve(units.size());
  for (const auto& unit : units) {
    if (unit && unit->source_file) sources.push_back(unit->source_file.get());
  }

  if (units.empty() || diagnostics.has_errors()) {
    return fail_with(diagnostics, sources, options);
  }

  if (options.emit == EmitKind::Ast) {
    for (const auto& unit : units) {
      cout << "// module " << unit->name << " (" << unit->file_path.string() << ")\n";
      cout << print_program(*unit->ast);
    }
    return 0;
  }

  // Step 3: semantic analysis across every module.
  TypeChecker checker(diagnostics);
  if (!checker.check_modules(units) || diagnostics.has_errors()) {
    return fail_with(diagnostics, sources, options);
  }

  // Step 4: lower each module into one TIR module. Non-root modules qualify
  // their symbols so two modules may define the same private helper name.
  TirBuilder tir_builder(diagnostics);
  auto tir_module = make_unique<tir::Module>();
  const ModuleUnit* entry_unit = nullptr;
  for (const auto& unit : units) {
    if (defines_main(*unit)) {
      entry_unit = unit.get();
      break;
    }
  }
  for (const auto& unit : units) {
    tir_builder.collect_destructors(
        unit.get() == entry_unit ? string() : unit->name, *unit->ast,
        *tir_module);
  }
  for (const auto& unit : units) {
    tir_builder.lower_module(unit.get() == entry_unit ? string() : unit->name,
                             *unit->ast, *tir_module);
  }
  if (!verify_tir_module(*tir_module, diagnostics) || diagnostics.has_errors()) {
    return fail_with(diagnostics, sources, options);
  }

  const bool include_debug_locs =
      options.emit_debug_info || is_development(options.runtime_configuration);

  if (options.emit == EmitKind::Tir) {
    cout << print_tir(*tir_module, include_debug_locs);
    return 0;
  }

  // A silent check has still verified the typed IR; there is nothing to print
  // and no later stage to run.
  if (options.emit == EmitKind::None) return 0;

  // The layout report needs the fully typed TIR module but nothing after it.
  if (options.emit == EmitKind::Layout) {
    cout << print_data_layout(*tir_module);
    return 0;
  }

  // Step 5: MLIR translation.
  mlir::DialectRegistry registry;
  register_all_dialects(registry);
  mlir::MLIRContext mlir_context(registry);
  mlir_context.loadAllAvailableDialects();

  mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
      translate_tir_to_mlir(*tir_module, mlir_context, diagnostics,
                            options.fast_math, options.runtime_configuration,
                            options.inspect_cdmm,
                            &checker.struct_field_table(),
                            options.emit_debug_info);
  if (!mlir_module || diagnostics.has_errors()) {
    return fail_with(diagnostics, sources, options);
  }

  if (options.verbose) {
    const GcRootAnalysisStats stats = gc_root_analysis_stats();
    cerr << "gc roots: " << stats.functions << " function(s), "
         << stats.slot_addresses << " slot address(es), "
         << stats.loads << " load(s), "
         << stats.liveness_probes << " liveness probe(s), "
         << stats.address_scans << " address scan(s)" << "\n";
  }

  if (options.emit == EmitKind::Mlir) {
    mlir::OpPrintingFlags print_flags;
    if (include_debug_locs) {
      print_flags.enableDebugInfo();
    }
    llvm::outs() << "// === Unlowered MLIR (nrq dialect) ===\n";
    mlir_module->print(llvm::outs(), print_flags);
    llvm::outs() << "\n\n";

    mlir::PassManager pm(&mlir_context);
    build_lowering_pipeline(pm, options.optimization_level != OptimizationLevel::O0,
                            options.emit_debug_info);
    if (mlir::failed(pm.run(*mlir_module))) {
      diagnostics.error(diag::kInternalError, SourceLocation{}, "MLIR pass pipeline failed");
      return fail_with(diagnostics, sources, options);
    }

    llvm::outs() << "// === Lowered MLIR (LLVM dialect) ===\n";
    mlir_module->print(llvm::outs(), print_flags);
    llvm::outs() << "\n";
    return 0;
  }

  // Step 6: lower MLIR to the LLVM dialect.
  mlir::PassManager pm(&mlir_context);
  build_lowering_pipeline(pm, options.optimization_level != OptimizationLevel::O0,
                          options.emit_debug_info);
  if (mlir::failed(pm.run(*mlir_module))) {
    diagnostics.error(diag::kInternalError, SourceLocation{}, "MLIR lowering failed");
    return fail_with(diagnostics, sources, options);
  }

  // Step 7: MLIR to LLVM IR (with DIBuilder metadata only when --debug is set).
  llvm::LLVMContext llvm_context;
  LlvmEmitOptions llvm_emit_options;
  llvm_emit_options.emit_debug_info = options.emit_debug_info;
  llvm_emit_options.primary_source_file =
      entry_unit != nullptr ? entry_unit->file_path.string()
                            : options.source_paths.front();
  llvm_emit_options.is_optimized =
      options.optimization_level != OptimizationLevel::O0;
  unique_ptr<llvm::Module> llvm_module = translate_mlir_to_llvm_ir(
      *mlir_module, llvm_context, llvm_emit_options, diagnostics);
  if (!llvm_module) {
    return fail_with(diagnostics, sources, options);
  }

  // Configure the target before optimizing: target IR analyses drive inline
  // costs, vector-width selection, and ABI lowering.
  OptimizationOptions backend_options;
  backend_options.level = options.optimization_level;
  backend_options.ipo = options.ipo_mode;
  backend_options.pgo = options.pgo_mode;
  backend_options.pgo_profile_path = options.pgo_profile_path;
  backend_options.pgo_cold = options.pgo_cold_mode;
  backend_options.target_profile = options.target_profile;
  backend_options.target_triple = options.target_triple;
  backend_options.target_cpu = options.target_cpu;
  backend_options.target_features = options.target_features;
  backend_options.remarks = !options.emit_remarks
      ? RemarkMode::None
      : (options.remarks_missed_only ? RemarkMode::Missed
                                     : RemarkMode::All);
  backend_options.remark_filter = options.remark_filter;

  TargetConfiguration target_config;
  if (!resolve_target_configuration(backend_options, target_config,
                                    diagnostics)) {
    return fail_with(diagnostics, sources, options);
  }

  if (options.emit == EmitKind::LlvmRaw) {
    llvm_module->print(llvm::outs(), nullptr);
    return 0;
  }

  unique_ptr<llvm::TargetMachine> target_machine =
      create_target_machine(*llvm_module, backend_options, target_config,
                            diagnostics);
  if (!target_machine) return fail_with(diagnostics, sources, options);

  if (options.verbose) {
    cerr << "optimization: " << optimization_level_name(options.optimization_level)
         << "\n"
         << "ipo: " << ipo_mode_name(options.ipo_mode)
         << " (whole-program lto)\n";
    if (options.pgo_mode != PgoMode::None) {
      cerr << "pgo: " << pgo_mode_name(options.pgo_mode);
      if (!options.pgo_profile_path.empty()) {
        cerr << " (profile: " << options.pgo_profile_path << ")";
      }
      cerr << " (cold: " << pgo_cold_mode_name(options.pgo_cold_mode) << ")\n";
    }
    cerr << "target: " << describe_target_configuration(target_config) << "\n";
  }

  if (!optimize_llvm_module(*llvm_module, *target_machine, backend_options,
                            diagnostics)) {
    return fail_with(diagnostics, sources, options);
  }

  if (options.emit == EmitKind::Llvm) {
    llvm_module->print(llvm::outs(), nullptr);
    return 0;
  }

  // Step 8: emit the object file.
  if (options.emit == EmitKind::Obj) {
    if (!emit_object_file(*llvm_module, options.output_path, *target_machine,
                          diagnostics)) {
      return fail_with(diagnostics, sources, options);
    }
    render_diagnostics(diagnostics, sources, render_options_for(options));
    return diagnostics.has_errors() ? 1 : 0;
  }

  string obj_file = options.obj_path;
  if (obj_file.empty()) {
    obj_file = options.output_path + ".o";
  }

  if (!emit_object_file(*llvm_module, obj_file, *target_machine, diagnostics)) {
    return fail_with(diagnostics, sources, options);
  }

  // Step 9: link against the Nirqoba runtime with the host C++ driver.
  LinkerEnvironment linker_env =
      load_linker_environment(options.toolchain_json, diagnostics);
  if (!linker_env.is_valid) {
    render_diagnostics(diagnostics, sources, render_options_for(options));
    return 4;  // Exit code 4: environment/toolchain error
  }

  const string runtime_lib_name =
      runtime_library_name(options.runtime_configuration);
  string runtime_lib = locate_runtime_lib(runtime_lib_name);
  if (runtime_lib.empty()) {
    diagnostics.error(
        diag::kLinkFailed, SourceLocation{},
        "cannot find " + runtime_lib_name + "; build the " +
            runtime_library_target(options.runtime_configuration) +
            " target first");
    return fail_with(diagnostics, sources, options);
  }

  vector<string> link_args = {
    "-o",
    options.output_path,
    obj_file,
    runtime_lib,
    "-pthread",
    "-ldl",
    "-lm",
  };

  // Instrumented objects reference __llvm_profile_* and the profile runtime
  // owns the raw-counter buffer and its atexit writer; the C++ driver does not
  // add compiler-rt's profile archive automatically.
  if (options.pgo_mode == PgoMode::Generate) {
    const string profile_runtime = locate_profile_runtime_lib();
    if (profile_runtime.empty()) {
      diagnostics.error(
          diag::kToolchainUnavailable, SourceLocation{},
          "cannot find libclang_rt.profile archive for --pgo-generate; install "
          "clang's compiler-rt or set NIRQOBA_PROFILE_RUNTIME to the archive "
          "path (NRQ5003)");
      return fail_with(diagnostics, sources, options);
    }
    link_args.push_back(profile_runtime);
  }

  for (const auto& lib_dir : linker_env.lib_dirs) {
    link_args.push_back("-L" + lib_dir);
  }
  // Expose the runtime output directory so opt-in static libraries
  // (nirqoba_sqlite, nirqoba_image, nirqoba_audio, nirqoba_font) resolve when
  // requested via Nirqoba.toml `[build] link_libs` or `--link-lib`, without
  // linking any of them into minimal binaries by default.
  {
    std::error_code ec;
    const fs::path runtime_dir = fs::path(runtime_lib).parent_path();
    if (!runtime_dir.empty() && fs::is_directory(runtime_dir, ec)) {
      link_args.push_back(
          "-L" + fs::weakly_canonical(runtime_dir, ec).string());
    }
  }
  if (const char* vulkan_sdk = std::getenv("VULKAN_SDK");
      vulkan_sdk != nullptr && vulkan_sdk[0] != '\0') {
    std::error_code ec;
    const fs::path sdk_root(vulkan_sdk);
    for (const fs::path& sdk_lib :
         {sdk_root / "lib", sdk_root / "lib64"}) {
      if (fs::is_directory(sdk_lib, ec)) {
        link_args.push_back("-L" + sdk_lib.string());
      }
    }
  }
  {
    const fs::path exe_dir = get_executable_dir();
    const fs::path vk_candidates[] = {
        exe_dir / ".." / "lib" / "vulkan",
        exe_dir / ".." / ".." / "lib" / "vulkan",
        exe_dir / ".." / ".." / ".." / "lib" / "vulkan",
    };
    for (const fs::path& vk_lib_dir : vk_candidates) {
      std::error_code ec;
      if (fs::is_directory(vk_lib_dir, ec)) {
        link_args.push_back("-L" +
                            fs::weakly_canonical(vk_lib_dir, ec).string());
        break;
      }
    }
  }

  for (const auto& lib : options.link_libs) {
    if (!lib.empty() && (lib[0] == '-' || lib.find('/') != string::npos ||
                         fs::path(lib).has_extension())) {
      // `--link-lib=-lfoo`, `--link-lib foo.a`, or a path to an archive.
      link_args.push_back(lib);
    } else {
      link_args.push_back("-l" + lib);
    }
  }
  for (const auto& extra_arg : options.link_args) {
    link_args.push_back(extra_arg);
  }

  ProcessResult link_res = run_process(linker_env.linker_path, link_args);
  if (!link_res.launched || link_res.exit_code != 0) {
    diagnostics.error(diag::kLinkFailed, SourceLocation{},
                      "linking failed with exit code " +
                          to_string(link_res.exit_code) + ":\n" + link_res.output +
                          link_res.error_output);
    return fail_with(diagnostics, sources, options);
  }

  render_diagnostics(diagnostics, sources, render_options_for(options));
  return diagnostics.has_errors() ? 1 : 0;
}

}  // namespace nirq
