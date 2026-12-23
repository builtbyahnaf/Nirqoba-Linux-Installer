// =============================================================================
// Nirqoba Linux Installer - Installation Engine
// Platform-safe payload inspection/extraction, path validation, PATH setup,
// and uninstaller registration. No GUI dependencies; usable from the X11 UI,
// CLI self-tests, and future unit tests.
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace nirqo::installer {

constexpr const char* kPayloadMagic = "NRQB";
constexpr int kExtractProgressMax = 80;

struct PayloadInfo {
    uint32_t file_count = 0;
    uint64_t total_bytes = 0;
};

struct InstallOptions {
    std::string install_root;
    bool add_to_path = true;
    bool per_user = false;
    std::string version;
    // When true, the installed compiler is exercised against embedded feature
    // sanity programs before the install is reported as completed.
    bool run_sanity_check = false;
};

enum class InstallOutcome {
    Completed,
    Cancelled,
    Failed,
};

using ProgressCallback = std::function<void(int percent, const std::string& status)>;
using CancelCallback = std::function<bool()>;

// Environment and default paths ------------------------------------------------

std::string GetHomeDirectory();
std::string GetDefaultInstallRoot(bool per_user);
bool IsElevated();

// Validation and payload helpers ----------------------------------------------

bool ValidateInstallRootDirectory(const std::string& install_root,
                                  std::string& out_canonical,
                                  std::string& out_error);

// Pure lexical normalization/validation of a payload-relative path.
bool ValidateRelativePayloadPath(const std::string& rel_path,
                                 std::string& out_normalized,
                                 std::string& out_error);

bool ValidateAndResolvePayloadPath(const std::string& canonical_root,
                                   const std::string& rel_path,
                                   std::string& out_dest,
                                   std::string& out_error);

// Validates the full NRQB container without writing anything.
bool InspectPayload(const uint8_t* data, size_t size, PayloadInfo* out_info,
                    std::string& out_error);

// Extracts and commits a payload into install_root. Returns true on success.
// Cancellation is reported through out_cancelled with a false return value.
bool ExtractPayloadToDirectory(const uint8_t* data, size_t size,
                               const std::string& install_root,
                               const ProgressCallback& on_progress,
                               const CancelCallback& is_cancelled,
                               std::string& out_error, bool& out_cancelled);

// Full install workflow: extract files (0..80%), configure PATH (86%),
// register uninstall metadata (94%), optionally run the post-install feature
// sanity check (94..99%), finish (100%). If run_sanity_check fails, the
// installation files stay in place but the outcome is Failed with an error
// describing the first failing feature.
InstallOutcome InstallNirqoba(const uint8_t* payload, size_t payload_size,
                              const InstallOptions& options,
                              const ProgressCallback& on_progress,
                              const CancelCallback& is_cancelled,
                              std::string& out_error);

// Deletes a file or directory tree without ever following symbolic links.
bool RemoveTreeNoFollow(const std::string& path, std::string& out_error);

// PATH integration -------------------------------------------------------------

bool AddToPath(const std::string& bin_dir, bool per_user, std::string& out_error);

// Uninstaller registration -----------------------------------------------------

std::string ShellSingleQuote(const std::string& value);
std::string MakeUninstallerScript(const std::string& install_root);
std::string MakeDesktopEntry(const std::string& install_root);
bool RegisterUninstaller(const std::string& canonical_root, bool per_user,
                         std::string& out_error);

}  // namespace nirqo::installer
