// =============================================================================
// Nirqoba Linux Installer - Post-install feature sanity check
// Compiles and runs embedded programs with the installed compiler to verify
// the language, runtime, standard library, FFI, opt-in shims, and debug
// runtime all work on the target machine. No GUI dependencies.
// =============================================================================
#pragma once

#include <string>

#include "installer_engine.hpp"

namespace nirqo::installer {

// Runs the installed compiler at <install_root>/bin/nirqoba against embedded
// .nrqba programs. Each check compiles and executes in a private temporary
// directory (removed on return) with per-process timeouts and cancellation.
//
// out_summary receives one [PASS]/[FAIL] line per check. Returns true only when
// every check passes; on failure out_error describes the first failure.
bool RunSanityChecks(const std::string& install_root,
                     const ProgressCallback& on_progress,
                     const CancelCallback& is_cancelled,
                     std::string& out_summary,
                     std::string& out_error);

}  // namespace nirqo::installer
