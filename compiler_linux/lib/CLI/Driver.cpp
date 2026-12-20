#include "nirqoba/CLI/Driver.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string_view>
#include <vector>

#include "nirqoba/Diagnostics/Diagnostic.h"
#include "nirqoba/Diagnostics/DiagnosticRenderer.h"
#include "nirqoba/Driver/ProcessRunner.h"
#include "nirqoba/Driver/TemporaryArtifact.h"
#include "nirqoba/Project/ProjectGraph.h"
#include "nirqoba/Version.h"

namespace nirq {
using namespace std;
namespace {

namespace fs = filesystem;

static void print_version() {
  cout << "Nirqoba version " << NIRQOBA_VERSION_LABEL << "\n\n"
            << "Copyright (c) Muhammad Tahmid Ahnaf\n\n"
            << "This project is dual-licensed under both the MIT License and the "
               "Apache License, Version 2.0 with LLVM Exceptions.\n\n"
            << "Using LLVM/MLIR: version " << NIRQOBA_LLVM_VERSION << "\n"
            << "Variant target: " << NIRQOBA_DEFAULT_TARGET_TRIPLE << "\n";
}

static void print_general_help() {
  cout << "Usage: nirqoba <command> <file.nrqba>... [options]\n\n"
            << "Commands:\n"
            << "  build [files...]     Compile Nirqoba source code or a project\n"
            << "  run   [files...]     Compile and run a program or a project\n"
            << "  check [files...]     Check source code for syntax and semantic errors\n"
            << "  test                 Build and run every program under tests/\n"
            << "  new   <dir>          Create a new multi-module project from the template\n"
            << "  version              Print compiler version and target information\n"
            << "  help [command]       Show help for a command\n\n"
            << "Global options:\n"
            << "  -h, --help           Show help message\n"
            << "  --version            Show version information\n";
}

static void print_command_help(string_view cmd) {
  if (cmd == "build") {
    cout << "Usage: nirqoba build <file.nrqba>... [options]\n\n"
              << "Options:\n"
              << "  -o <path>            Output executable or object file path\n"
              << "  --out-dir <dir>      Directory to place output artifacts\n"
              << "  --module-path <dir>  Extra directory searched for imported modules\n"
              << "  --emit=<kind>        Emit intermediate stage and stop\n"
              << "                       Kinds: ast, layout, tir, mlir, llvm, llvm-raw, obj\n"
              << "  -O<level>            Optimization level: -O0, -O1, -O2, -O3,\n"
              << "                       -Os, -Oz (default: -O2)\n"
              << "  --opt-level=<level>  Long form of -O<level> (0-3, s, z)\n"
              << "  --ipo=<mode>         Interprocedural optimization: standard,\n"
              << "                       aggressive, minimal (default: standard)\n"
              << "  --pgo-generate       Instrument for profile generation\n"
              << "  --pgo-use=<file>     Optimize with a merged instrumentation profile\n"
              << "  --pgo-sample=<file>  Optimize with an LLVM sample profile\n"
              << "  --pgo-cold=<mode>    Cold-function treatment: default, optsize,\n"
              << "                       minsize, optnone (default: default)\n"
              << "  --target-profile=<p> Target profile: portable, native, explicit\n"
              << "                       (default: inferred; portable without target flags)\n"
              << "  --target <triple>    Explicit target triple (e.g. x86_64-unknown-linux-gnu)\n"
              << "  --target-cpu <cpu>   Target CPU model, or 'native' for the host\n"
              << "  --target-features <f> LLVM target feature string (e.g. +avx2)\n"
              << "  --native             Shorthand for --target-profile=native\n"
              << "  --remarks[=mode]     Print LLVM optimization remarks to stderr;\n"
              << "                       mode is 'all', 'missed', or a pass name\n"
              << "                       (e.g. loop-vectorize)\n"
              << "  --fast-math          Allow FP reassociation and FMA contraction\n"
              << "  --inspect-cdmm       Report every automated memory decision to\n"
              << "                       stderr: site, strategy and why\n"
              << "  --debug              Emit LLVM debug metadata (!dbg, CU, subprograms)\n"
              << "                       and preserve TIR/MLIR source locations\n"
              << "  --debug-enabled      Development configuration: link the debug\n"
              << "                       runtime and emit GC instrumentation (tags,\n"
              << "                       events) for dev tooling\n"
              << "  --link-lib <name>    Link an additional system or static library\n"
              << "                       (e.g. vulkan, sqlite3; adds -l if omitted)\n"
              << "  --link-arg <arg>     Pass a raw flag directly to the system linker\n"
              << "  --verbose            Enable verbose output\n";
  } else if (cmd == "run") {
    cout << "Usage: nirqoba run <file.nrqba>... [options] [-- <args>...]\n\n"
              << "Options:\n"
              << "  --keep-artifacts     Keep the generated executable and object\n"
              << "                       (the default removes them after the run)\n"
              << "  --out-dir <dir>      Directory for temporary build artifacts\n"
              << "  --module-path <dir>  Extra directory searched for imported modules\n"
              << "  -O<level>            Optimization level (default: -O2)\n"
              << "  --ipo=<mode>         Interprocedural optimization: standard,\n"
              << "                       aggressive, minimal (default: standard)\n"
              << "  --pgo-generate       Instrument for profile generation\n"
              << "  --pgo-use=<file>     Optimize with a merged instrumentation profile\n"
              << "  --pgo-sample=<file>  Optimize with an LLVM sample profile\n"
              << "  --pgo-cold=<mode>    Cold-function treatment: default, optsize,\n"
              << "                       minsize, optnone (default: default)\n"
              << "  --target-profile=<p> Target profile: portable, native, explicit\n"
              << "  --target <triple>    Explicit target triple\n"
              << "  --target-cpu <cpu>   Target CPU model, or 'native'\n"
              << "  --target-features <f> LLVM target feature string\n"
              << "  --native             Shorthand for --target-profile=native\n"
              << "  --remarks[=mode]     Print LLVM optimization remarks to stderr;\n"
              << "                       mode is 'all', 'missed', or a pass name\n"
              << "                       (e.g. loop-vectorize)\n"
              << "  --fast-math          Allow FP reassociation and FMA contraction\n"
              << "  --inspect-cdmm       Report every automated memory decision to\n"
              << "                       stderr: site, strategy and why\n"
              << "  --debug              Emit LLVM debug metadata (!dbg, CU, subprograms)\n"
              << "                       and preserve TIR/MLIR source locations\n"
              << "  --debug-enabled      Development configuration: link the debug\n"
              << "                       runtime and emit GC instrumentation\n"
              << "  --link-lib <name>    Link an additional system or static library\n"
              << "  --link-arg <arg>     Pass a raw flag directly to the system linker\n"
              << "  --verbose            Enable verbose output\n";
  } else if (cmd == "check") {
    cout << "Usage: nirqoba check <file.nrqba>... [options]\n\n"
              << "Options:\n"
              << "  --module-path <dir>  Extra directory searched for imported modules\n"
              << "  --emit=<kind>        Emit checked stage (ast or tir)\n"
              << "  --debug              Enable relocatable Rust-style diagnostics and TIR locations\n"
              << "  --debug-enabled      Enable relocatable Rust-style diagnostics and TIR locations\n";
  } else if (cmd == "test") {
    cout << "Usage: nirqoba test [options] [-- <args>...]\n\n"
              << "Builds and runs every program under the current project's\n"
              << "tests/ tree. A project is a directory with a Nirqoba.toml.\n"
              << "Arguments after '--' are forwarded to each test executable.\n";
  } else if (cmd == "new") {
    cout << "Usage: nirqoba new <dir>\n\n"
              << "Creates <dir> with Nirqoba.toml, src/main.nrqba,\n"
              << "src/greeting.nrqba and a README.\n"
              << "The directory must be new or empty.\n";
  } else {
    print_general_help();
  }
}

static bool parse_emit_kind(string_view str, EmitKind& kind) {
  if (str == "ast")  { kind = EmitKind::Ast; return true; }
  if (str == "layout") { kind = EmitKind::Layout; return true; }
  if (str == "tir")  { kind = EmitKind::Tir; return true; }
  if (str == "mlir") { kind = EmitKind::Mlir; return true; }
  if (str == "llvm") { kind = EmitKind::Llvm; return true; }
  if (str == "llvm-raw") { kind = EmitKind::LlvmRaw; return true; }
  if (str == "obj")  { kind = EmitKind::Obj; return true; }
  return false;
}

// --- `nirqoba new` project template -----------------------------------------

static constexpr const char* kProjectManifestTemplate = R"([package]
name = "@NAME@"
version = "0.1.0"

[bin]
name = "@NAME@"
path = "src/main.nrqba"
)";

static constexpr const char* kProjectMainTemplate = R"(// Entry point of the project.
//
// Build: nirqoba build
// Run:   nirqoba run -- <arguments>

import greeting;

int function main(string[] args) {
    greeting.greet(args.length);
    return 0;
}
)";

static constexpr const char* kProjectGreetingTemplate = R"(module greeting;

// Called from main with the number of command-line arguments.
public void function greet(int argument_count) {
    if (argument_count == 0) {
        print("Hello from Nirqoba!");
        return;
    }
    print("Hello from Nirqoba, with arguments!");
}
)";

static bool write_scaffold_file(const fs::path& path, const string& contents,
                                string& error) {
  ofstream out(path, ios::binary | ios::trunc);
  if (!out) {
    error = "cannot create '" + path.string() + "'";
    return false;
  }
  out << contents;
  if (!out) {
    error = "cannot write '" + path.string() + "'";
    return false;
  }
  return true;
}

static int create_project(const string& directory) {
  fs::path root(directory);
  // `nirqoba new myproj/` names the same directory as `myproj`; without this
  // the empty filename makes the package name fall back to "project".
  if (root.filename().empty()) root = root.parent_path();
  error_code ec;

  if (fs::exists(root, ec) && !fs::is_empty(root, ec)) {
    DiagnosticEngine diag;
    diag.error(diag::kProjectScaffoldFailed, SourceLocation{},
               "directory '" + directory + "' already exists and is not empty");
    render_diagnostics(diag, nullptr);
    return 1;
  }

  // Build the whole project in a sibling staging directory and rename it into
  // place. A failed write therefore cannot leave a project with some of its
  // files, and an existing empty target is only removed at the commit point.
  TemporaryDirectory staging(
      TemporaryDirectory::make_staged_path(root), root);
  if (!staging.create()) {
    DiagnosticEngine diag;
    diag.error(diag::kProjectScaffoldFailed, SourceLocation{},
               "cannot create a staging directory beside '" + directory + "'");
    render_diagnostics(diag, nullptr);
    return 1;
  }

  fs::create_directories(staging.staged_path() / "src", ec);
  if (ec) {
    DiagnosticEngine diag;
    diag.error(diag::kProjectScaffoldFailed, SourceLocation{},
               "cannot create project directories in '" + directory + "': " +
                   ec.message());
    render_diagnostics(diag, nullptr);
    return 1;
  }

  const string name = root.filename().empty() ? string("project")
                                              : root.filename().string();
  string manifest = kProjectManifestTemplate;
  constexpr const char* kNamePlaceholder = "@NAME@";
  for (size_t at = manifest.find(kNamePlaceholder); at != string::npos;
       at = manifest.find(kNamePlaceholder))
    manifest.replace(at, string_view(kNamePlaceholder).size(), name);
  string error;
  if (!write_scaffold_file(staging.staged_path() / "Nirqoba.toml", manifest,
                           error) ||
      !write_scaffold_file(staging.staged_path() / "src" / "main.nrqba",
                           kProjectMainTemplate, error) ||
      !write_scaffold_file(staging.staged_path() / "src" / "greeting.nrqba",
                           kProjectGreetingTemplate, error)) {
    DiagnosticEngine diag;
    diag.error(diag::kProjectScaffoldFailed, SourceLocation{}, error);
    render_diagnostics(diag, nullptr);
    return 1;
  }

  string readme = "# " + name + "\n\n"
      "A Nirqoba project.\n\n"
      "## Layout\n\n"
      "- `Nirqoba.toml` - the project manifest: package, entry points and path "
      "dependencies.\n"
      "- `src/main.nrqba` - entry point; `main` receives the command-line "
      "arguments.\n"
      "- `src/greeting.nrqba` - a module imported by the entry point.\n\n"
      "## Build and run\n\n"
      "```text\n"
      "nirqoba build\n"
      "nirqoba run -- one two\n"
      "```\n\n"
      "A path dependency is added to the manifest and imported by name:\n\n"
      "```toml\n"
      "[dependencies]\n"
      "utils = { path = \"../utils\" }\n"
      "```\n";
  if (!write_scaffold_file(staging.staged_path() / "README.md", readme,
                           error)) {
    DiagnosticEngine diag;
    diag.error(diag::kProjectScaffoldFailed, SourceLocation{}, error);
    render_diagnostics(diag, nullptr);
    return 1;
  }

  if (!staging.publish()) {
    DiagnosticEngine diag;
    diag.error(diag::kProjectScaffoldFailed, SourceLocation{},
               "cannot publish project directory '" + directory + "'");
    render_diagnostics(diag, nullptr);
    return 1;
  }

  cout << "created project '" << name << "' in " << directory << "\n"
            << "  Nirqoba.toml\n"
            << "  src/main.nrqba\n"
            << "  src/greeting.nrqba\n"
            << "  README.md\n\n"
            << "next:\n"
            << "  cd " << directory << "\n"
            << "  nirqoba run\n";
  return 0;
}

// The pipeline options every command starts from: the project graph's search
// space and every compiler configuration flag. Each command adds its own inputs
// and outputs to a copy, so a build and a test run set the same configuration
// without keeping two lists in step.
static PipelineOptions base_pipeline_options(const CommandLineOptions& options) {
  PipelineOptions pipe_opts;
  pipe_opts.source_paths = options.source_paths;
  pipe_opts.module_search_paths = options.module_paths;
  pipe_opts.module_mappings = options.module_mappings;
  pipe_opts.verbose = options.verbose;
  pipe_opts.optimization_level = options.optimization_level;
  pipe_opts.ipo_mode = options.ipo_mode;
  pipe_opts.pgo_mode = options.pgo_mode;
  pipe_opts.pgo_profile_path = options.pgo_profile_path;
  pipe_opts.pgo_cold_mode = options.pgo_cold_mode;
  pipe_opts.target_profile = options.target_profile;
  pipe_opts.target_triple = options.target_triple;
  pipe_opts.target_cpu = options.target_cpu;
  pipe_opts.target_features = options.target_features;
  pipe_opts.emit_remarks = options.emit_remarks;
  pipe_opts.remarks_missed_only = options.remarks_missed_only;
  pipe_opts.remark_filter = options.remark_filter;
  pipe_opts.fast_math = options.fast_math;
  pipe_opts.inspect_cdmm = options.inspect_cdmm;
  pipe_opts.emit_debug_info = options.emit_debug_info;
  pipe_opts.link_libs = options.link_libs;
  pipe_opts.link_args = options.link_args;
  // The flag is the only place the two configurations differ at the command
  // line; everything downstream is derived from this one value.
  pipe_opts.runtime_configuration = runtime_configuration(options.debug_enabled);
  return pipe_opts;
}

// `nirqoba test` runs every program under the project's `tests/` tree. A test
// is an ordinary program with `main`: it builds against the project's module
// graph and passes when it exits 0.
static int run_project_tests(const ProjectGraph& project,
                             const CommandLineOptions& options) {
  error_code ec;
  const fs::path tests_root = project.root / "tests";
  if (!fs::is_directory(tests_root, ec)) {
    DiagnosticEngine diag;
    diag.error(diag::kMissingEntryPoint, SourceLocation{},
               "project '" + project.manifest.package_name +
                   "' has no 'tests' directory beside '" +
                   project.manifest.manifest_path().string() + "'");
    render_diagnostics(diag, nullptr);
    return 1;
  }

  vector<fs::path> tests;
  vector<fs::path> pending{tests_root};
  while (!pending.empty()) {
    const fs::path directory = pending.back();
    pending.pop_back();
    for (const auto& entry : fs::directory_iterator(directory, ec)) {
      if (entry.is_directory()) {
        pending.push_back(entry.path());
        continue;
      }
      if (entry.path().extension() == ".nrqba") tests.push_back(entry.path());
    }
  }
  sort(tests.begin(), tests.end());
  if (tests.empty()) {
    DiagnosticEngine diag;
    diag.error(diag::kMissingEntryPoint, SourceLocation{},
               "project '" + project.manifest.package_name +
                   "' has no test programs under 'tests'");
    render_diagnostics(diag, nullptr);
    return 1;
  }

  const fs::path out_directory(options.out_dir);
  fs::create_directories(out_directory, ec);
  if (ec) {
    DiagnosticEngine diag;
    diag.error(diag::kInvalidCommandLine, SourceLocation{},
               "cannot use output directory '" + out_directory.string() +
                   "': " + ec.message());
    render_diagnostics(diag, nullptr);
    return 2;
  }

  int failed = 0;
  for (const fs::path& test : tests) {
    error_code relative_error;
    const string name =
        fs::relative(test, project.root, relative_error).generic_string();

    // Two tests can share a stem (`a/util.nrqba`, `b/util.nrqba`). Naming the
    // artifacts after the relative path keeps them from overwriting each other.
    string artifact = name;
    for (char& c : artifact) {
      if (c == '/' || c == '\\' || c == ':') c = '_';
    }
    if (artifact.size() > 6 &&
        artifact.compare(artifact.size() - 6, 6, ".nrqba") == 0)
      artifact.erase(artifact.size() - 6);

    PipelineOptions pipe_opts = base_pipeline_options(options);
    pipe_opts.source_paths = {test.string()};
    pipe_opts.output_path = (out_directory / artifact).string();
    pipe_opts.obj_path = (out_directory / (artifact + ".o")).string();
    pipe_opts.emit = EmitKind::Exe;

    DiagnosticEngine diag;
    const int built = run_pipeline(pipe_opts, diag);
    const ProcessResult run_res =
        built == 0
            ? run_process(pipe_opts.output_path, options.trailing_args)
            : ProcessResult{};
    // A test binary is scratch: remove it and its object whether it built, ran
    // or failed, so `nirqoba test` leaves nothing behind.
    error_code cleanup_error;
    fs::remove(pipe_opts.output_path, cleanup_error);
    fs::remove(pipe_opts.obj_path, cleanup_error);

    if (built != 0) {
      cout << "test " << name << " ... FAILED (build)\n";
      ++failed;
      continue;
    }
    if (!run_res.launched) {
      cout << "test " << name << " ... FAILED (start)\n";
      ++failed;
      continue;
    }
    if (!run_res.output.empty()) cout << run_res.output;
    if (!run_res.error_output.empty()) cerr << run_res.error_output;
    if (run_res.exit_code != 0) {
      cout << "test " << name << " ... FAILED (exit " << run_res.exit_code
           << ")\n";
      ++failed;
      continue;
    }
    cout << "test " << name << " ... ok\n";
  }

  if (failed != 0)
    cout << failed << " of " << tests.size() << " test program(s) failed\n";
  return failed == 0 ? 0 : 1;
}

}  // namespace

bool parse_command_line(int argc, const char* const* argv,
                        CommandLineOptions& options,
                        string& error_message) {
  if (argc <= 1) {
    options.command = CommandKind::Help;
    return true;
  }

  int idx = 1;
  string first = argv[idx++];

  if (first == "--version" || first == "-v") {
    options.command = CommandKind::Version;
    return true;
  }
  if (first == "--help" || first == "-h") {
    options.command = CommandKind::Help;
    if (idx < argc) options.help_topic = argv[idx++];
    return true;
  }

  if (first == "version") {
    options.command = CommandKind::Version;
    return true;
  }
  if (first == "help") {
    options.command = CommandKind::Help;
    if (idx < argc) options.help_topic = argv[idx++];
    return true;
  }

  if (first == "new") {
    options.command = CommandKind::New;
    while (idx < argc) {
      string arg = argv[idx++];
      if (arg == "--help" || arg == "-h") {
        options.command = CommandKind::Help;
        options.help_topic = "new";
        return true;
      }
      if (arg.rfind("-", 0) == 0) {
        error_message = "unknown option '" + arg + "' for 'new'";
        return false;
      }
      if (!options.project_dir.empty()) {
        error_message = "'new' takes exactly one project directory";
        return false;
      }
      options.project_dir = move(arg);
    }
    if (options.project_dir.empty()) {
      error_message = "no project directory specified for 'new'";
      return false;
    }
    return true;
  }

  if (first == "build") {
    options.command = CommandKind::Build;
  } else if (first == "run") {
    options.command = CommandKind::Run;
  } else if (first == "check") {
    options.command = CommandKind::Check;
  } else if (first == "test") {
    options.command = CommandKind::Test;
  } else {
    error_message = "unknown command '" + first + "'";
    return false;
  }

  // Parse options and source path for build/run/check
  bool seen_dash_dash = false;
  while (idx < argc) {
    string arg = argv[idx++];
    if (seen_dash_dash) {
      options.trailing_args.push_back(move(arg));
      continue;
    }
    if (arg == "--") {
      seen_dash_dash = true;
      continue;
    }
    if (arg == "--help" || arg == "-h") {
      options.command = CommandKind::Help;
      options.help_topic = first;
      return true;
    }
    if (arg == "--verbose") {
      options.verbose = true;
      continue;
    }
    if (arg.rfind("-O", 0) == 0) {
      OptimizationLevel level = options.optimization_level;
      if (!parse_optimization_level(string_view(arg).substr(2), level)) {
        error_message = "invalid optimization level '" + arg +
                        "'; expected -O0, -O1, -O2, -O3, -Os, or -Oz";
        return false;
      }
      options.optimization_level = level;
      continue;
    }
    if (arg == "--opt-level") {
      if (idx >= argc) {
        error_message = "missing level after '--opt-level'";
        return false;
      }
      OptimizationLevel level = options.optimization_level;
      if (!parse_optimization_level(argv[idx++], level)) {
        error_message = "invalid optimization level; expected 0, 1, 2, 3, s, or z";
        return false;
      }
      options.optimization_level = level;
      continue;
    }
    if (arg.rfind("--opt-level=", 0) == 0) {
      OptimizationLevel level = options.optimization_level;
      if (!parse_optimization_level(string_view(arg).substr(12), level)) {
        error_message = "invalid optimization level '" +
                        arg.substr(12) + "'; expected 0, 1, 2, 3, s, or z";
        return false;
      }
      options.optimization_level = level;
      continue;
    }
    if (arg == "--ipo") {
      if (idx >= argc) {
        error_message = "missing mode after '--ipo'";
        return false;
      }
      if (!parse_ipo_mode(argv[idx++], options.ipo_mode)) {
        error_message = "invalid interprocedural mode; expected standard, "
                        "aggressive, or minimal";
        return false;
      }
      continue;
    }
    if (arg.rfind("--ipo=", 0) == 0) {
      IpoMode mode = options.ipo_mode;
      if (!parse_ipo_mode(string_view(arg).substr(6), mode)) {
        error_message = "invalid interprocedural mode '" + arg.substr(6) +
                        "'; expected standard, aggressive, or minimal";
        return false;
      }
      options.ipo_mode = mode;
      continue;
    }
    if (arg == "--pgo-generate") {
      if (options.pgo_mode != PgoMode::None &&
          options.pgo_mode != PgoMode::Generate) {
        error_message = "conflicting profile-guided optimization options";
        return false;
      }
      options.pgo_mode = PgoMode::Generate;
      continue;
    }
    if (arg == "--pgo-use" || arg.rfind("--pgo-use=", 0) == 0) {
      string profile_path;
      if (arg == "--pgo-use") {
        if (idx >= argc) {
          error_message = "missing profile after '--pgo-use'";
          return false;
        }
        profile_path = argv[idx++];
      } else {
        profile_path = arg.substr(10);
      }
      if (profile_path.empty()) {
        error_message = "empty profile path for '--pgo-use'";
        return false;
      }
      if (options.pgo_mode != PgoMode::None &&
          options.pgo_mode != PgoMode::Use) {
        error_message = "conflicting profile-guided optimization options";
        return false;
      }
      options.pgo_mode = PgoMode::Use;
      options.pgo_profile_path = move(profile_path);
      continue;
    }
    if (arg == "--pgo-sample" || arg.rfind("--pgo-sample=", 0) == 0) {
      string profile_path;
      if (arg == "--pgo-sample") {
        if (idx >= argc) {
          error_message = "missing profile after '--pgo-sample'";
          return false;
        }
        profile_path = argv[idx++];
      } else {
        profile_path = arg.substr(13);
      }
      if (profile_path.empty()) {
        error_message = "empty profile path for '--pgo-sample'";
        return false;
      }
      if (options.pgo_mode != PgoMode::None &&
          options.pgo_mode != PgoMode::Sample) {
        error_message = "conflicting profile-guided optimization options";
        return false;
      }
      options.pgo_mode = PgoMode::Sample;
      options.pgo_profile_path = move(profile_path);
      continue;
    }
    if (arg == "--pgo-cold" || arg.rfind("--pgo-cold=", 0) == 0) {
      string_view mode;
      if (arg == "--pgo-cold") {
        if (idx >= argc) {
          error_message = "missing mode after '--pgo-cold'";
          return false;
        }
        mode = argv[idx++];
      } else {
        mode = string_view(arg).substr(11);
      }
      if (!parse_pgo_cold_mode(mode, options.pgo_cold_mode)) {
        error_message = "invalid cold-function mode '" + string(mode) +
                        "'; expected default, optsize, minsize, or optnone";
        return false;
      }
      continue;
    }
    if (arg == "--native") {
      options.target_profile = TargetProfile::Native;
      options.target_profile_specified = true;
      options.native_profile_requested = true;
      continue;
    }
    if (arg == "--target-profile") {
      if (idx >= argc) {
        error_message = "missing profile after '--target-profile'";
        return false;
      }
      if (!parse_target_profile(argv[idx++], options.target_profile)) {
        error_message = "invalid target profile; expected portable, native, or "
                        "explicit";
        return false;
      }
      options.target_profile_specified = true;
      continue;
    }
    if (arg.rfind("--target-profile=", 0) == 0) {
      const string_view profile = string_view(arg).substr(17);
      if (!parse_target_profile(profile, options.target_profile)) {
        error_message = "invalid target profile '" + string(profile) +
                        "'; expected portable, native, or explicit";
        return false;
      }
      options.target_profile_specified = true;
      continue;
    }
    if (arg == "--target" || arg == "--target-triple") {
      if (idx >= argc) {
        error_message = "missing triple after '" + arg + "'";
        return false;
      }
      options.target_triple = argv[idx++];
      continue;
    }
    if (arg.rfind("--target=", 0) == 0) {
      options.target_triple = arg.substr(9);
      continue;
    }
    if (arg.rfind("--target-triple=", 0) == 0) {
      options.target_triple = arg.substr(16);
      continue;
    }
    if (arg == "--target-cpu") {
      if (idx >= argc) {
        error_message = "missing CPU model after '--target-cpu'";
        return false;
      }
      string cpu = argv[idx++];
      if (cpu == "native") {
        options.target_profile = TargetProfile::Native;
        options.target_profile_specified = true;
        options.native_profile_requested = true;
      } else {
        options.target_cpu = move(cpu);
      }
      continue;
    }
    if (arg.rfind("--target-cpu=", 0) == 0) {
      string cpu = arg.substr(13);
      if (cpu == "native") {
        options.target_profile = TargetProfile::Native;
        options.target_profile_specified = true;
        options.native_profile_requested = true;
      } else {
        options.target_cpu = move(cpu);
      }
      continue;
    }
    if (arg == "--target-features") {
      if (idx >= argc) {
        error_message = "missing feature string after '--target-features'";
        return false;
      }
      options.target_features = argv[idx++];
      continue;
    }
    if (arg.rfind("--target-features=", 0) == 0) {
      options.target_features = arg.substr(18);
      continue;
    }
    if (arg == "--remarks") {
      options.emit_remarks = true;
      continue;
    }
    if (arg == "--fast-math") {
      options.fast_math = true;
      continue;
    }
    if (arg == "--inspect-cdmm") {
      options.inspect_cdmm = true;
      continue;
    }
    if (arg == "--debug") {
      options.emit_debug_info = true;
      continue;
    }
    if (arg == "--debug-enabled") {
      options.debug_enabled = true;
      continue;
    }
    if (arg == "--keep-artifacts") {
      options.keep_artifacts = true;
      continue;
    }
    if (arg.rfind("--remarks=", 0) == 0) {
      string_view mode = string_view(arg).substr(10);
      options.emit_remarks = true;
      if (mode == "all") {
        options.remarks_missed_only = false;
        options.remark_filter.clear();
      } else if (mode == "missed") {
        options.remarks_missed_only = true;
        options.remark_filter.clear();
      } else if (!mode.empty()) {
        // Any other value narrows reporting to passes whose name contains it,
        // which is how `--remarks=loop-vectorize` asks a single question.
        options.remarks_missed_only = false;
        options.remark_filter = string(mode);
      } else {
        error_message = "empty remark mode; expected 'all', 'missed', or a "
                        "pass name";
        return false;
      }
      continue;
    }
    if (arg == "-o") {
      if (idx >= argc) {
        error_message = "missing path after '-o'";
        return false;
      }
      options.output_path = argv[idx++];
      continue;
    }
    if (arg.rfind("-o", 0) == 0 && arg.size() > 2) {
      options.output_path = arg.substr(2);
      continue;
    }
    if (arg == "--out-dir") {
      if (idx >= argc) {
        error_message = "missing directory after '--out-dir'";
        return false;
      }
      options.out_dir = argv[idx++];
      continue;
    }
    if (arg.rfind("--out-dir=", 0) == 0) {
      options.out_dir = arg.substr(10);
      continue;
    }
    if (arg == "--module-path") {
      if (idx >= argc) {
        error_message = "missing directory after '--module-path'";
        return false;
      }
      options.module_paths.push_back(argv[idx++]);
      continue;
    }
    if (arg.rfind("--module-path=", 0) == 0) {
      options.module_paths.push_back(arg.substr(14));
      continue;
    }
    if (arg == "--link-lib") {
      if (idx >= argc) {
        error_message = "missing library name after '--link-lib'";
        return false;
      }
      string lib_name = argv[idx++];
      if (lib_name.empty()) {
        error_message = "empty library name for '--link-lib'";
        return false;
      }
      options.link_libs.push_back(move(lib_name));
      continue;
    }
    if (arg.rfind("--link-lib=", 0) == 0) {
      string lib_name = arg.substr(11);
      if (lib_name.empty()) {
        error_message = "empty library name for '--link-lib'";
        return false;
      }
      options.link_libs.push_back(move(lib_name));
      continue;
    }
    if (arg == "--link-arg") {
      if (idx >= argc) {
        error_message = "missing argument after '--link-arg'";
        return false;
      }
      string extra = argv[idx++];
      if (extra.empty()) {
        error_message = "empty argument for '--link-arg'";
        return false;
      }
      options.link_args.push_back(move(extra));
      continue;
    }
    if (arg.rfind("--link-arg=", 0) == 0) {
      string extra = arg.substr(11);
      if (extra.empty()) {
        error_message = "empty argument for '--link-arg'";
        return false;
      }
      options.link_args.push_back(move(extra));
      continue;
    }
    if (arg.rfind("--emit=", 0) == 0) {
      string_view kind_str = string_view(arg).substr(7);
      if (!parse_emit_kind(kind_str, options.emit)) {
        error_message = "invalid emit kind '" + string(kind_str) +
                        "'; expected ast, layout, tir, mlir, llvm, llvm-raw, or obj";
        return false;
      }
      options.emit_specified = true;
      continue;
    }
    if (arg.rfind("-", 0) == 0) {
      error_message = "unknown option '" + arg + "'";
      return false;
    }

    // For `nirqoba run`, positional arguments that appear after the script name
    // (and do not name an additional `.nrqba` source file) belong to the
    // executed program, just like arguments after `--`.
    const bool is_nrqba_source =
        arg.size() >= 6 &&
        arg.compare(arg.size() - 6, 6, ".nrqba") == 0;
    if (options.command == CommandKind::Run && !options.source_paths.empty() &&
        !is_nrqba_source) {
      options.trailing_args.push_back(move(arg));
      seen_dash_dash = true;
      continue;
    }

    options.source_paths.push_back(move(arg));
  }

  // Infer the profile when the user did not name one. Any explicit target
  // input means the build is tied to a known deployment target; otherwise the
  // output stays on the portable x86-64 baseline.
  if (!options.target_profile_specified) {
    const bool has_explicit_target =
        !options.target_triple.empty() ||
        (!options.target_cpu.empty() && options.target_cpu != "generic") ||
        !options.target_features.empty();
    options.target_profile = has_explicit_target ? TargetProfile::Explicit
                                                 : TargetProfile::Portable;
  }

  if (options.pgo_mode == PgoMode::Use &&
      options.pgo_profile_path.empty()) {
    error_message = "'--pgo-use' requires a merged profile file";
    return false;
  }
  if (options.pgo_mode == PgoMode::Sample &&
      options.pgo_profile_path.empty()) {
    error_message = "'--pgo-sample' requires a sample profile file";
    return false;
  }

  // A command may run without a source file: the driver builds the project in
  // the current directory when it finds a `Nirqoba.toml`. `test` always does,
  // because it runs the project's own test programs.
  if (options.command == CommandKind::Test && !options.source_paths.empty()) {
    error_message = "'test' runs the current project and takes no source file";
    return false;
  }

  if (options.command == CommandKind::Check) {
    if (options.emit_specified &&
        options.emit != EmitKind::Ast &&
        options.emit != EmitKind::Tir) {
      error_message = "'check' only supports --emit=ast or --emit=tir";
      return false;
    }
  }

  return true;
}

int run_driver(int argc, const char* const* argv) {
  CommandLineOptions options;
  string error_message;
  if (!parse_command_line(argc, argv, options, error_message)) {
    DiagnosticEngine diag;
    diag.error(diag::kInvalidCommandLine, SourceLocation{}, error_message);
    render_diagnostics(diag, nullptr);
    return 2;  // Exit code 2: invalid usage
  }

  if (options.command == CommandKind::Version) {
    print_version();
    return 0;
  }

  if (options.command == CommandKind::New) {
    return create_project(options.project_dir);
  }

  if (options.command == CommandKind::Help) {
    if (options.help_topic.empty()) {
      print_general_help();
    } else {
      print_command_help(options.help_topic);
    }
    return 0;
  }

  // A project is a directory with a `Nirqoba.toml`. `test` always works on a
  // project, and the other commands fall back to the current directory's
  // project when no source file is named.
  ProjectGraph project;
  bool project_mode = false;
  if (options.command == CommandKind::Test || options.source_paths.empty()) {
    error_code ec;
    const fs::path current_directory = fs::current_path(ec);
    DiagnosticEngine diag;
    if (ec || !fs::exists(current_directory / "Nirqoba.toml")) {
      diag.error(diag::kInvalidCommandLine, SourceLocation{},
                 options.command == CommandKind::Test
                     ? "'test' needs a 'Nirqoba.toml' in the current directory"
                     : "no source file was named and the current directory "
                       "has no 'Nirqoba.toml'");
      render_diagnostics(diag, nullptr);
      return 2;
    }
    if (!load_project_graph(current_directory, project, diag)) {
      render_diagnostics(diag, nullptr);
      return 1;
    }
    project_mode = true;
    if (options.command != CommandKind::Check &&
        options.command != CommandKind::Test && !project.has_bin) {
      diag.error(diag::kMissingEntryPoint, SourceLocation{},
                 "project '" + project.manifest.package_name +
                     "' has no binary entry point: add '[bin]' or "
                     "'src/main.nrqba'");
      render_diagnostics(diag, nullptr);
      return 1;
    }
    // The project's `src/` trees and its named dependency modules are the
    // search space, so the resolver reads the graph the manifest described.
    for (const string& search_path : project.module_search_paths)
      options.module_paths.push_back(search_path);
    for (const ProjectModule& module : project.modules)
      options.module_mappings.push_back(
          ModuleMapping{module.name, module.file.string()});
    for (const string& lib : project.link_libs) {
      if (std::find(options.link_libs.begin(), options.link_libs.end(), lib) ==
          options.link_libs.end()) {
        options.link_libs.push_back(lib);
      }
    }
    options.link_args.insert(options.link_args.end(),
                             project.link_args.begin(),
                             project.link_args.end());
    if (options.command == CommandKind::Test)
      return run_project_tests(project, options);
    if (options.command == CommandKind::Check && !project.has_bin) {
      // A library-only project is checked through its library entry point. A
      // project with neither section has nothing to check, and pushing an empty
      // path would only produce a confusing "cannot open ''" error.
      if (project.lib_entry.empty()) {
        diag.error(diag::kMissingEntryPoint, SourceLocation{},
                   "project '" + project.manifest.package_name +
                       "' has no entry point: add '[bin]' or '[lib]'");
        render_diagnostics(diag, nullptr);
        return 1;
      }
      options.source_paths.push_back(project.lib_entry.string());
    } else {
      options.source_paths.push_back(project.bin_entry.string());
    }
  }

  // Determine artifact paths. A project names its artifact after its package;
  // otherwise the first source file on the command line names it. Imported
  // modules do not produce separate outputs.
  fs::path src_path(options.source_paths.front());
  string stem = project_mode ? project.manifest.package_name
                             : src_path.stem().string();
  fs::path out_directory = fs::path(options.out_dir);
  // `--out-dir` may name a directory that does not exist yet. Creating it
  // before the artifact leases are made keeps a missing directory from
  // surfacing as a staged-output failure partway through a build.
  error_code out_directory_error;
  fs::create_directories(out_directory, out_directory_error);
  if (out_directory_error) {
    DiagnosticEngine diag;
    diag.error(diag::kInvalidCommandLine, SourceLocation{},
               "cannot use output directory '" + out_directory.string() +
                   "': " + out_directory_error.message());
    render_diagnostics(diag, nullptr);
    return 2;
  }

  string output_file = options.output_path;
  if (output_file.empty()) {
    if (options.emit == EmitKind::Obj) {
      output_file = (out_directory / (stem + ".o")).string();
    } else {
      output_file = (out_directory / stem).string();
    }
  }

  // `-o sub/app` may name a directory that does not exist yet. Creating it
  // here means the staged artifact lease and the final publish both have a
  // parent, instead of failing partway through the build.
  const fs::path output_parent = fs::path(output_file).parent_path();
  if (!output_parent.empty()) {
    error_code output_parent_error;
    fs::create_directories(output_parent, output_parent_error);
    if (output_parent_error) {
      DiagnosticEngine diag;
      diag.error(diag::kInvalidCommandLine, SourceLocation{},
                 "cannot create output directory '" +
                     output_parent.string() + "': " +
                     output_parent_error.message());
      render_diagnostics(diag, nullptr);
      return 2;
    }
  }

  const fs::path object_directory =
      output_parent.empty() ? fs::path(".") : output_parent;
  string obj_file = (object_directory / (stem + ".o")).string();

  // `run` owns its executable and object only for the duration of the run.
  // `build` owns them as outputs, but stages each one so a failed compile or
  // link cannot leave a partial artifact at the final path. Both cases use the
  // same move-only lease; only publication differs.
  const EmitKind effective_emit =
      options.command == CommandKind::Run ? EmitKind::Exe : options.emit;
  const bool writes_artifacts =
      (options.command == CommandKind::Run ||
       options.command == CommandKind::Build) &&
      (effective_emit == EmitKind::Exe || effective_emit == EmitKind::Obj);

  optional<TemporaryArtifact> output_lease;
  optional<TemporaryArtifact> object_lease;
  if (writes_artifacts) {
    output_lease.emplace(TemporaryArtifact::make_staged_path(output_file),
                         output_file);
    if (effective_emit == EmitKind::Exe) {
      object_lease.emplace(TemporaryArtifact::make_staged_path(obj_file),
                           obj_file);
    }
  }

  PipelineOptions pipe_opts = base_pipeline_options(options);
  pipe_opts.output_path =
      output_lease ? output_lease->staged_path().string() : output_file;
  pipe_opts.obj_path = object_lease ? object_lease->staged_path().string()
                                    : pipe_opts.output_path;

  if (options.command == CommandKind::Check) {
    // Without an explicit `--emit`, `check` only reports diagnostics: printing
    // the whole TIR module to stdout is not what a silent check asked for.
    pipe_opts.emit =
        options.emit_specified ? options.emit : EmitKind::None;
    DiagnosticEngine diag;
    // For check without emit, run_pipeline up to TIR then stop
    int ret = run_pipeline(pipe_opts, diag);
    return ret;
  }

  if (options.command == CommandKind::Build) {
    pipe_opts.emit = options.emit;
    DiagnosticEngine diag;
    int ret = run_pipeline(pipe_opts, diag);
    if (ret != 0) return ret;

    // Object and executable are published as one failure-atomic set. The
    // transaction keeps the previous finals as hard-link backups and restores
    // both if either replacement fails, so a returned failure cannot leave a
    // new object beside an old executable.
    ArtifactTransaction transaction;
    if (object_lease) transaction.add(std::move(*object_lease));
    if (output_lease) transaction.add(std::move(*output_lease));
    if (!transaction.publish()) {
      diag.error(diag::kArtifactPublishFailed, SourceLocation{},
                 "could not publish build artifacts for '" + output_file +
                     "'");
      render_diagnostics(diag, nullptr);
      return 1;
    }
    return 0;
  }

  if (options.command == CommandKind::Run) {
    pipe_opts.emit = EmitKind::Exe;
    DiagnosticEngine diag;
    int ret = run_pipeline(pipe_opts, diag);
    if (ret != 0) return ret;

    // The executable is still owned by its lease while it runs. A crash or a
    // non-zero program exit therefore reaches the same cleanup as success.
    const string executable = pipe_opts.output_path;
    ProcessResult run_res = run_process(executable, options.trailing_args);
    if (!run_res.launched) {
      diag.error(diag::kProgramFailedToStart, SourceLocation{},
                 "failed to execute '" + executable + "': " + run_res.output);
      render_diagnostics(diag, nullptr);
      return 1;
    }

    // The program's streams belong to the program's caller: its output goes to
    // this process's standard output and its diagnostics to standard error, so a
    // shell pipeline sees the same split the program produced.
    if (!run_res.output.empty()) {
      cout << run_res.output;
    }
    if (!run_res.error_output.empty()) {
      cerr << run_res.error_output;
    }

    if (options.keep_artifacts) {
      ArtifactTransaction transaction;
      if (object_lease) transaction.add(std::move(*object_lease));
      if (output_lease) transaction.add(std::move(*output_lease));
      if (!transaction.publish()) {
        diag.error(diag::kArtifactPublishFailed, SourceLocation{},
                   "could not keep the generated artifacts");
        render_diagnostics(diag, nullptr);
        return 1;
      }
    }
    return run_res.exit_code;
  }

  return 0;
}

}  // namespace nirq
