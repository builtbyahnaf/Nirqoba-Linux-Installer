#include "installer_engine.hpp"

#include "installer_sanity.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <pwd.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace nirqo::installer {
namespace {

bool StartsWith(std::string_view value, std::string_view prefix) {
    return value.size() >= prefix.size() &&
           value.compare(0, prefix.size(), prefix) == 0;
}

bool EndsWith(std::string_view value, std::string_view suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string ErrnoMessage(const char* what, const std::string& path) {
    return std::string(what) + " '" + path + "': " + std::strerror(errno);
}

std::string TrimTrailingSlashes(std::string path) {
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    return path;
}

std::string ParentDirectory(const std::string& path) {
    const std::string norm = TrimTrailingSlashes(path);
    if (norm == "/") return {};
    const size_t pos = norm.rfind('/');
    if (pos == std::string::npos) return {};
    if (pos == 0) return "/";
    return norm.substr(0, pos);
}

std::string BaseName(const std::string& path) {
    const std::string norm = TrimTrailingSlashes(path);
    if (norm == "/") return "/";
    const size_t pos = norm.rfind('/');
    return pos == std::string::npos ? norm : norm.substr(pos + 1);
}

bool LstatPath(const std::string& path, struct stat& st, int& out_errno) {
    if (::lstat(path.c_str(), &st) == 0) {
        out_errno = 0;
        return true;
    }
    out_errno = errno;
    return false;
}

bool ReadU16Le(const uint8_t* p, uint16_t& value) {
    value = static_cast<uint16_t>(p[0]) |
            (static_cast<uint16_t>(p[1]) << 8);
    return true;
}

bool ReadU32Le(const uint8_t* p, uint32_t& value) {
    value = static_cast<uint32_t>(p[0]) |
            (static_cast<uint32_t>(p[1]) << 8) |
            (static_cast<uint32_t>(p[2]) << 16) |
            (static_cast<uint32_t>(p[3]) << 24);
    return true;
}

bool IsValidUtf8(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            ++i;
            continue;
        }
        size_t need = 0;
        uint32_t cp = 0;
        if ((c & 0xE0) == 0xC0) {
            need = 1;
            cp = c & 0x1F;
            if (cp == 0) return false;
        } else if ((c & 0xF0) == 0xE0) {
            need = 2;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            need = 3;
            cp = c & 0x07;
            if (cp > 4) return false;
        } else {
            return false;
        }
        if (i + need >= s.size()) return false;
        for (size_t k = 1; k <= need; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (need == 1 && cp < 0x80) return false;
        if (need == 2 && cp < 0x800) return false;
        if (need == 3 && cp < 0x10000) return false;
        if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += need + 1;
    }
    return true;
}

// Lexically canonicalizes an absolute path, rejecting '..', control
// characters, and relative inputs. Collapses duplicate slashes and '.'.
bool NormalizeAbsolutePath(const std::string& input, std::string& out,
                           std::string& error) {
    out.clear();
    error.clear();
    if (input.empty()) {
        error = "Installation directory path is empty.";
        return false;
    }
    if (input.find('\0') != std::string::npos) {
        error = "Installation directory path contains an invalid NUL character.";
        return false;
    }
    if (input.front() != '/') {
        error = "Installation directory must be an absolute path.";
        return false;
    }
    for (unsigned char ch : input) {
        if (ch < 0x20 || ch == 0x7F) {
            error = "Installation directory path contains a control character.";
            return false;
        }
    }
    std::vector<std::string> parts;
    size_t pos = 0;
    while (pos < input.size()) {
        size_t next = input.find('/', pos);
        if (next == std::string::npos) next = input.size();
        const std::string seg = input.substr(pos, next - pos);
        if (seg.empty() || seg == ".") {
            // Skip separators and current-directory components.
        } else if (seg == "..") {
            error = "Installation directory path cannot contain '..' segments.";
            return false;
        } else {
            parts.push_back(seg);
        }
        pos = next + 1;
    }
    if (parts.empty()) {
        out = "/";
        return true;
    }
    out = "/";
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i != 0) out.push_back('/');
        out += parts[i];
    }
    return true;
}

bool RealPath(const std::string& path, std::string& out) {
    char* resolved = ::realpath(path.c_str(), nullptr);
    if (!resolved) return false;
    out = resolved;
    std::free(resolved);
    return true;
}

// Resolves existing symlink prefixes while preserving the non-existing tail.
bool ResolveCanonicalWithExistingPrefix(const std::string& lexical,
                                        std::string& out, std::string& error) {
    out.clear();
    error.clear();
    std::string existing = lexical;
    for (;;) {
        struct stat st {};
        int err = 0;
        if (LstatPath(existing, st, err)) break;
        if (err != ENOENT && err != ENOTDIR) {
            error = ErrnoMessage("Cannot inspect installation directory", existing);
            return false;
        }
        if (existing == "/") break;
        existing = ParentDirectory(existing);
        if (existing.empty()) existing = "/";
    }

    std::string resolved_existing;
    if (!RealPath(existing, resolved_existing)) {
        error = ErrnoMessage("Cannot resolve installation directory", existing);
        return false;
    }
    std::string suffix;
    if (existing == "/") {
        suffix = lexical.size() > 1 ? lexical.substr(1) : "";
        out = resolved_existing == "/" ? "/" + suffix
                                       : TrimTrailingSlashes(resolved_existing) +
                                             "/" + suffix;
    } else {
        suffix = lexical.size() > existing.size() ? lexical.substr(existing.size())
                                                  : "";
        out = TrimTrailingSlashes(resolved_existing) + suffix;
    }
    out = TrimTrailingSlashes(out);
    return true;
}

bool CanonicalizeMaybeMissing(const std::string& raw, std::string& out,
                              std::string& error) {
    std::string lexical;
    if (!NormalizeAbsolutePath(raw, lexical, error)) return false;
    return ResolveCanonicalWithExistingPrefix(lexical, out, error);
}

bool IsDirectoryNoSymlink(const std::string& path) {
    struct stat st {};
    int err = 0;
    if (!LstatPath(path, st, err)) return false;
    return S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode);
}

bool IsRegularFileNoSymlink(const std::string& path) {
    struct stat st {};
    int err = 0;
    if (!LstatPath(path, st, err)) return false;
    return S_ISREG(st.st_mode) && !S_ISLNK(st.st_mode);
}

bool IsDirectoryEmpty(const std::string& path, bool& empty,
                      std::string& error) {
    empty = true;
    error.clear();
    DIR* dir = ::opendir(path.c_str());
    if (!dir) {
        error = ErrnoMessage("Cannot read directory", path);
        return false;
    }
    struct dirent* entry = nullptr;
    errno = 0;
    while ((entry = ::readdir(dir)) != nullptr) {
        if (std::strcmp(entry->d_name, ".") == 0 ||
            std::strcmp(entry->d_name, "..") == 0) {
            continue;
        }
        empty = false;
        break;
    }
    const int read_errno = errno;
    ::closedir(dir);
    if (read_errno != 0) {
        error = ErrnoMessage("Cannot read directory", path);
        return false;
    }
    return true;
}

std::set<std::string> BuildProtectedDirectories() {
    std::set<std::string> protected_dirs;
    auto add = [&](const std::string& path) {
        if (path.empty()) return;
        std::string canonical;
        std::string ignored;
        if (CanonicalizeMaybeMissing(path, canonical, ignored) && canonical != "/") {
            protected_dirs.insert(canonical);
        } else if (!canonical.empty()) {
            protected_dirs.insert(canonical);
        }
    };

    static const char* const kSystemDirs[] = {
        "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib32",
        "/lib64", "/libx32", "/media", "/mnt", "/opt", "/proc", "/root",
        "/run", "/sbin", "/srv", "/sys", "/tmp", "/usr", "/usr/bin",
        "/usr/local", "/usr/local/bin", "/usr/local/sbin", "/usr/sbin",
        "/var", "/var/tmp", "/var/lib", "/var/log",
    };
    for (const char* dir : kSystemDirs) add(dir);

    const std::string home = GetHomeDirectory();
    if (!home.empty()) {
        add(home);
        add(home + "/Desktop");
        add(home + "/Documents");
        add(home + "/Downloads");
        add(home + "/.config");
        add(home + "/.local");
        add(home + "/.local/bin");
        add(home + "/.local/share");
        add(home + "/.cache");
    }
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && *xdg) add(xdg);
    if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg && *xdg) add(xdg);
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) add(xdg);
    return protected_dirs;
}

bool IsProtectedDirectory(const std::string& canonical_path) {
    if (canonical_path == "/") return true;
    const std::set<std::string> dirs = BuildProtectedDirectories();
    return dirs.find(canonical_path) != dirs.end();
}

// Creates all missing directories in an absolute, normalized path. Existing
// path components must be real directories, never symlinks.
bool CreateDirectoriesRecursive(const std::string& path, std::string& error) {
    error.clear();
    if (path.empty() || path.front() != '/') {
        error = "Invalid directory path for creation.";
        return false;
    }
    const std::string normalized =
        path == "/" ? path : TrimTrailingSlashes(path);
    if (normalized == "/") return true;

    size_t pos = 1;
    while (pos <= normalized.size()) {
        size_t next = normalized.find('/', pos);
        if (next == std::string::npos) next = normalized.size();
        const std::string prefix = normalized.substr(0, next);
        struct stat st {};
        int err = 0;
        if (LstatPath(prefix, st, err)) {
            if (S_ISLNK(st.st_mode)) {
                error = "Refusing to traverse symbolic link during installation: " + prefix;
                return false;
            }
            if (!S_ISDIR(st.st_mode)) {
                error = "Path component exists as a file instead of a directory: " + prefix;
                return false;
            }
        } else {
            if (err != ENOENT) {
                error = ErrnoMessage("Cannot inspect directory", prefix);
                return false;
            }
            if (::mkdir(prefix.c_str(), 0755) != 0) {
                if (errno != EEXIST) {
                    error = ErrnoMessage("Failed to create directory", prefix);
                    return false;
                }
                if (!IsDirectoryNoSymlink(prefix)) {
                    error = "Failed to create directory (not a real directory): " + prefix;
                    return false;
                }
            }
        }
        if (next == normalized.size()) break;
        pos = next + 1;
    }
    return true;
}

bool CheckWritableParent(const std::string& canonical_root, std::string& error) {
    std::string probe = canonical_root;
    for (;;) {
        struct stat st {};
        int err = 0;
        if (LstatPath(probe, st, err)) {
            if (!S_ISDIR(st.st_mode)) {
                probe = ParentDirectory(probe);
                if (probe.empty()) probe = "/";
                continue;
            }
            if (::access(probe.c_str(), W_OK | X_OK) == 0) return true;
            error = "You do not have permission to write to '" + probe +
                    "'. Choose a different installation directory, enable "
                    "'Install for current user only', or run the installer with "
                    "administrative privileges.";
            return false;
        }
        if (probe == "/") {
            error = "The root directory is not writable.";
            return false;
        }
        probe = ParentDirectory(probe);
        if (probe.empty()) probe = "/";
    }
}

bool WriteAllFd(int fd, const uint8_t* data, size_t size,
                const CancelCallback& is_cancelled, bool& cancelled) {
    size_t written = 0;
    while (written < size) {
        if (is_cancelled && is_cancelled()) {
            cancelled = true;
            return false;
        }
        const size_t chunk = std::min<size_t>(size - written, 1024u * 1024u);
        const ssize_t n = ::write(fd, data + written, chunk);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        written += static_cast<size_t>(n);
    }
    return true;
}

bool ReadWholeFile(const std::string& path, bool& exists, std::string& out,
                   std::string& error) {
    exists = false;
    out.clear();
    error.clear();
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (errno == ENOENT) return true;
        error = ErrnoMessage("Cannot open", path);
        return false;
    }
    exists = true;
    char buffer[65536];
    for (;;) {
        const ssize_t n = ::read(fd, buffer, sizeof(buffer));
        if (n < 0) {
            if (errno == EINTR) continue;
            error = ErrnoMessage("Cannot read", path);
            ::close(fd);
            return false;
        }
        if (n == 0) break;
        out.append(buffer, static_cast<size_t>(n));
    }
    if (::close(fd) != 0) {
        error = ErrnoMessage("Cannot close", path);
        return false;
    }
    return true;
}

bool WriteWholeFile(const std::string& path, const std::string& content,
                    mode_t mode, std::string& error) {
    error.clear();
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                    mode);
    if (fd < 0) {
        error = ErrnoMessage("Cannot write", path);
        return false;
    }
    size_t offset = 0;
    while (offset < content.size()) {
        const ssize_t n = ::write(fd, content.data() + offset,
                                  content.size() - offset);
        if (n < 0) {
            if (errno == EINTR) continue;
            error = ErrnoMessage("Failed while writing", path);
            ::close(fd);
            return false;
        }
        if (n == 0) {
            error = "Failed while writing '" + path + "': zero-byte write.";
            ::close(fd);
            return false;
        }
        offset += static_cast<size_t>(n);
    }
    if (::close(fd) != 0) {
        error = ErrnoMessage("Cannot close", path);
        return false;
    }
    if (::chmod(path.c_str(), mode) != 0) {
        error = ErrnoMessage("Cannot set permissions on", path);
        return false;
    }
    return true;
}

std::string EscapeShellDoubleQuoted(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (char ch : value) {
        switch (ch) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '$': out += "\\$"; break;
            case '`': out += "\\`"; break;
            default: out.push_back(ch); break;
        }
    }
    return out;
}

std::string EscapeDesktopExecArgument(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (char ch : value) {
        switch (ch) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '$': out += "\\$"; break;
            case '`': out += "\\`"; break;
            case '%': out += "%%"; break;
            default: out.push_back(ch); break;
        }
    }
    return out;
}

constexpr const char* kPathBlockBegin = "# >>> Nirqoba PATH >>>";
constexpr const char* kPathBlockEnd = "# <<< Nirqoba PATH <<<";

std::string MakePathBlock(const std::string& bin_dir) {
    const std::string escaped = EscapeShellDoubleQuoted(bin_dir);
    std::string block;
    block += kPathBlockBegin;
    block += "\ncase \":$PATH:\" in\n";
    block += "    *\":";
    block += escaped;
    block += ":\"*) ;;\n";
    block += "    *) export PATH=\"";
    block += escaped;
    block += ":$PATH\" ;;\n";
    block += "esac\n";
    block += kPathBlockEnd;
    block += "\n";
    return block;
}

bool UpsertManagedPathBlock(const std::string& file_path,
                            const std::string& bin_dir, std::string& error) {
    bool exists = false;
    std::string existing;
    if (!ReadWholeFile(file_path, exists, existing, error)) return false;
    mode_t file_mode = 0644;
    if (exists) {
        struct stat st {};
        if (::stat(file_path.c_str(), &st) == 0) {
            file_mode = st.st_mode & 0777;
        }
    }

    const std::string block = MakePathBlock(bin_dir);
    std::string updated;
    const size_t begin_pos = existing.find(kPathBlockBegin);
    if (begin_pos != std::string::npos) {
        const size_t end_marker = existing.find(kPathBlockEnd, begin_pos);
        if (end_marker != std::string::npos) {
            size_t end_pos = end_marker + std::strlen(kPathBlockEnd);
            if (end_pos < existing.size() && existing[end_pos] == '\n') ++end_pos;
            updated = existing.substr(0, begin_pos) + block + existing.substr(end_pos);
        } else {
            updated = existing;
            if (!updated.empty() && updated.back() != '\n') updated.push_back('\n');
            updated += block;
        }
    } else {
        updated = existing;
        if (!updated.empty() && updated.back() != '\n') updated.push_back('\n');
        updated += block;
    }
    return WriteWholeFile(file_path, updated, file_mode, error);
}

bool ForceSymlink(const std::string& link_path, const std::string& target,
                  std::string& error) {
    error.clear();
    const std::string parent = ParentDirectory(link_path);
    if (!parent.empty()) {
        if (!CreateDirectoriesRecursive(parent, error)) return false;
    }
    struct stat st {};
    int err = 0;
    if (LstatPath(link_path, st, err)) {
        if (S_ISLNK(st.st_mode)) {
            if (::unlink(link_path.c_str()) != 0) {
                error = ErrnoMessage("Failed to replace symbolic link", link_path);
                return false;
            }
        } else {
            error = "Refusing to replace existing non-symlink file: " + link_path;
            return false;
        }
    } else if (err != ENOENT) {
        error = ErrnoMessage("Cannot inspect", link_path);
        return false;
    }
    if (::symlink(target.c_str(), link_path.c_str()) != 0) {
        error = ErrnoMessage("Failed to create symbolic link", link_path);
        return false;
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Environment helpers
// ---------------------------------------------------------------------------

std::string GetHomeDirectory() {
    if (const char* home = std::getenv("HOME"); home && *home) {
        return home;
    }
    const struct passwd* pw = ::getpwuid(::getuid());
    if (pw && pw->pw_dir && *pw->pw_dir) return pw->pw_dir;
    return {};
}

bool IsElevated() { return ::geteuid() == 0; }

std::string GetDefaultInstallRoot(bool per_user) {
    if (per_user) {
        const std::string home = GetHomeDirectory();
        if (!home.empty()) return TrimTrailingSlashes(home) + "/.local/share/nirqoba";
        return "/tmp/nirqoba";
    }
    return "/opt/nirqoba";
}

// ---------------------------------------------------------------------------
// Path validation
// ---------------------------------------------------------------------------

bool ValidateInstallRootDirectory(const std::string& install_root,
                                  std::string& out_canonical,
                                  std::string& out_error) {
    out_canonical.clear();
    out_error.clear();

    std::string lexical_root;
    if (!NormalizeAbsolutePath(install_root, lexical_root, out_error)) {
        return false;
    }
    {
        struct stat lexical_st {};
        int lexical_err = 0;
        if (LstatPath(lexical_root, lexical_st, lexical_err) &&
            S_ISLNK(lexical_st.st_mode)) {
            out_error = "Installation directory cannot be a symbolic link.";
            return false;
        }
    }
    if (!CanonicalizeMaybeMissing(lexical_root, out_canonical, out_error)) {
        return false;
    }
    if (out_canonical == "/") {
        out_error = "Installation directory must be a subfolder, not the filesystem root.";
        return false;
    }
    if (IsProtectedDirectory(out_canonical)) {
        out_error = "Refusing to install directly into a protected system or user directory: " +
                    out_canonical;
        return false;
    }

    struct stat st {};
    int err = 0;
    if (LstatPath(out_canonical, st, err)) {
        if (S_ISLNK(st.st_mode)) {
            out_error = "Installation directory cannot be a symbolic link.";
            return false;
        }
        if (!S_ISDIR(st.st_mode)) {
            out_error = "Installation path exists and is not a directory: " + out_canonical;
            return false;
        }
        bool empty = true;
        if (!IsDirectoryEmpty(out_canonical, empty, out_error)) return false;
        if (!empty) {
            const bool looks_installed =
                IsRegularFileNoSymlink(out_canonical + "/bin/nirqoba") &&
                IsDirectoryNoSymlink(out_canonical + "/lib/std");
            if (!looks_installed) {
                out_error = "Installation directory is not empty and does not contain an "
                            "existing Nirqoba installation: " + out_canonical;
                return false;
            }
        }
    } else if (err != ENOENT) {
        out_error = ErrnoMessage("Cannot inspect installation directory", out_canonical);
        return false;
    }

    if (!CheckWritableParent(out_canonical, out_error)) return false;
    return true;
}

bool ValidateRelativePayloadPath(const std::string& rel_path,
                                 std::string& out_normalized,
                                 std::string& out_error) {
    out_normalized.clear();
    out_error.clear();
    if (rel_path.empty()) {
        out_error = "Payload entry has an empty relative path.";
        return false;
    }
    if (rel_path.find('\0') != std::string::npos) {
        out_error = "Payload entry path contains an embedded NUL character.";
        return false;
    }
    if (!IsValidUtf8(rel_path)) {
        out_error = "Installer payload contains an invalid UTF-8 file path.";
        return false;
    }
    for (unsigned char ch : rel_path) {
        if (ch < 0x20 || ch == 0x7F) {
            out_error = "Payload entry path contains a control character.";
            return false;
        }
    }
    if (rel_path.front() == '/' || rel_path.front() == '\\') {
        out_error = "Payload entry path must be relative (leading separator rejected).";
        return false;
    }

    std::string normalized;
    size_t pos = 0;
    while (pos < rel_path.size()) {
        size_t next = rel_path.find_first_of("/\\", pos);
        if (next == std::string::npos) next = rel_path.size();
        const std::string seg = rel_path.substr(pos, next - pos);
        if (seg.empty() || seg == "." || seg == "..") {
            out_error = "Payload entry path contains an invalid segment ('.', '..', or empty).";
            return false;
        }
        if (!normalized.empty()) normalized.push_back('/');
        normalized += seg;
        if (next == rel_path.size()) break;
        pos = next + 1;
        if (pos == rel_path.size()) {
            out_error = "Payload entry path cannot end with a directory separator.";
            return false;
        }
    }
    if (normalized.empty()) {
        out_error = "Payload entry path is empty after normalization.";
        return false;
    }
    out_normalized = std::move(normalized);
    return true;
}

bool ValidateAndResolvePayloadPath(const std::string& canonical_root,
                                   const std::string& rel_path,
                                   std::string& out_dest,
                                   std::string& out_error) {
    out_dest.clear();
    out_error.clear();

    if (canonical_root.empty() || canonical_root.front() != '/' ||
        canonical_root == "/") {
        out_error = "Invalid canonical installation root.";
        return false;
    }
    std::string normalized_rel;
    if (!ValidateRelativePayloadPath(rel_path, normalized_rel, out_error)) {
        return false;
    }
    const std::string root = TrimTrailingSlashes(canonical_root);
    const std::string combined = root + "/" + normalized_rel;
    std::string dest;
    if (!NormalizeAbsolutePath(combined, dest, out_error)) return false;
    const std::string expected_prefix = root + "/";
    if (dest.size() <= expected_prefix.size() ||
        dest.compare(0, expected_prefix.size(), expected_prefix) != 0) {
        out_error = "Payload entry escapes target installation directory.";
        return false;
    }
    out_dest = std::move(dest);
    return true;
}

// ---------------------------------------------------------------------------
// Payload inspection
// ---------------------------------------------------------------------------

bool InspectPayload(const uint8_t* data, size_t size, PayloadInfo* out_info,
                    std::string& out_error) {
    out_error.clear();
    if (out_info) *out_info = PayloadInfo{};
    if (!data || size < 8) {
        out_error = "Corrupt or invalid installer payload header.";
        return false;
    }
    if (std::memcmp(data, kPayloadMagic, 4) != 0) {
        out_error = "Corrupt or invalid installer payload header.";
        return false;
    }
    uint32_t file_count = 0;
    ReadU32Le(data + 4, file_count);
    if (file_count == 0) {
        out_error = "Installer payload does not contain any files.";
        return false;
    }
    if (file_count > 1000000u) {
        out_error = "Installer payload declares an unreasonable file count.";
        return false;
    }

    size_t offset = 8;
    uint64_t total_bytes = 0;
    for (uint32_t i = 0; i < file_count; ++i) {
        if (size - offset < 2) {
            out_error = "Truncated installer payload while reading entry path length.";
            return false;
        }
        uint16_t path_len = 0;
        ReadU16Le(data + offset, path_len);
        offset += 2;
        if (path_len == 0 || size - offset < path_len) {
            out_error = "Corrupt or truncated installer payload entry path.";
            return false;
        }
        const std::string rel(reinterpret_cast<const char*>(data + offset), path_len);
        offset += path_len;
        std::string normalized;
        if (!ValidateRelativePayloadPath(rel, normalized, out_error)) return false;
        if (size - offset < 4) {
            out_error = "Truncated installer payload while reading entry file size.";
            return false;
        }
        uint32_t file_size = 0;
        ReadU32Le(data + offset, file_size);
        offset += 4;
        if (size - offset < file_size) {
            out_error = "Truncated installer payload while reading entry file contents.";
            return false;
        }
        offset += file_size;
        total_bytes += file_size;
    }
    if (offset != size) {
        out_error = "Installer payload contains unexpected trailing data.";
        return false;
    }
    if (out_info) {
        out_info->file_count = file_count;
        out_info->total_bytes = total_bytes;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Safe recursive deletion (never follows symlinks)
// ---------------------------------------------------------------------------

bool RemoveTreeNoFollow(const std::string& path, std::string& out_error) {
    out_error.clear();
    struct stat st {};
    int err = 0;
    if (!LstatPath(path, st, err)) {
        if (err == ENOENT || err == ENOTDIR) return true;
        out_error = ErrnoMessage("Cannot inspect", path);
        return false;
    }
    if (!S_ISDIR(st.st_mode) || S_ISLNK(st.st_mode)) {
        if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
            out_error = ErrnoMessage("Failed to remove", path);
            return false;
        }
        return true;
    }
    DIR* dir = ::opendir(path.c_str());
    if (!dir) {
        out_error = ErrnoMessage("Cannot open directory for removal", path);
        return false;
    }
    bool ok = true;
    struct dirent* entry = nullptr;
    errno = 0;
    while ((entry = ::readdir(dir)) != nullptr) {
        if (std::strcmp(entry->d_name, ".") == 0 ||
            std::strcmp(entry->d_name, "..") == 0) {
            continue;
        }
        const std::string child = path + "/" + entry->d_name;
        std::string child_error;
        if (!RemoveTreeNoFollow(child, child_error)) {
            ok = false;
            if (out_error.empty()) out_error = child_error;
        }
    }
    ::closedir(dir);
    if (::rmdir(path.c_str()) != 0 && errno != ENOENT) {
        if (ok) out_error = ErrnoMessage("Failed to remove directory", path);
        ok = false;
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Payload extraction
// ---------------------------------------------------------------------------

bool ExtractPayloadToDirectory(const uint8_t* data, size_t size,
                               const std::string& install_root,
                               const ProgressCallback& on_progress,
                               const CancelCallback& is_cancelled,
                               std::string& out_error, bool& out_cancelled) {
    out_error.clear();
    out_cancelled = false;

    PayloadInfo info;
    if (!InspectPayload(data, size, &info, out_error)) return false;

    std::string canonical_root;
    if (!ValidateInstallRootDirectory(install_root, canonical_root, out_error)) {
        return false;
    }

    const std::string parent = ParentDirectory(canonical_root);
    if (parent.empty() || (parent == "/" && canonical_root == "/")) {
        out_error = "Installation directory must be a subfolder on the filesystem.";
        return false;
    }
    if (!CreateDirectoriesRecursive(parent, out_error)) return false;

    // Inspect existing destination state before touching disk.
    bool root_exists = false;
    bool root_empty = false;
    struct stat root_st {};
    int stat_err = 0;
    if (LstatPath(canonical_root, root_st, stat_err)) {
        if (S_ISLNK(root_st.st_mode)) {
            out_error = "Installation directory cannot be a symbolic link.";
            return false;
        }
        if (!S_ISDIR(root_st.st_mode)) {
            out_error = "Installation path exists and is not a directory: " + canonical_root;
            return false;
        }
        root_exists = true;
        if (!IsDirectoryEmpty(canonical_root, root_empty, out_error)) return false;
        if (!root_empty) {
            const bool looks_installed =
                IsRegularFileNoSymlink(canonical_root + "/bin/nirqoba") &&
                IsDirectoryNoSymlink(canonical_root + "/lib/std");
            if (!looks_installed) {
                out_error = "Installation directory is not empty and does not contain an "
                            "existing Nirqoba installation: " + canonical_root;
                return false;
            }
        }
    } else if (stat_err != ENOENT) {
        out_error = ErrnoMessage("Cannot inspect installation directory", canonical_root);
        return false;
    }

    // Create a private staging directory next to the destination so the final
    // commit is an atomic rename where possible and a cancelled install leaves
    // no partial files in the target location.
    std::string staging_template = parent + "/.nirqoba-install-XXXXXX";
    std::vector<char> staging_buf(staging_template.begin(), staging_template.end());
    staging_buf.push_back('\0');
    char* staging_c = ::mkdtemp(staging_buf.data());
    if (!staging_c) {
        out_error = ErrnoMessage("Failed to create staging directory in", parent);
        return false;
    }
    const std::string staging_dir(staging_c);
    ::chmod(staging_dir.c_str(), 0700);

    struct StagingGuard {
        std::string path;
        bool committed = false;
        ~StagingGuard() {
            if (!committed && !path.empty()) {
                std::string ignored;
                RemoveTreeNoFollow(path, ignored);
            }
        }
    } guard{staging_dir, false};

    uint32_t file_count = 0;
    ReadU32Le(data + 4, file_count);

    size_t offset = 8;
    for (uint32_t i = 0; i < file_count; ++i) {
        if (is_cancelled && is_cancelled()) {
            out_cancelled = true;
            return false;
        }
        uint16_t path_len = 0;
        ReadU16Le(data + offset, path_len);
        offset += 2;
        const std::string rel_raw(reinterpret_cast<const char*>(data + offset), path_len);
        offset += path_len;
        uint32_t file_size = 0;
        ReadU32Le(data + offset, file_size);
        offset += 4;
        const uint8_t* file_bytes = data + offset;
        offset += file_size;

        std::string normalized_rel;
        if (!ValidateRelativePayloadPath(rel_raw, normalized_rel, out_error)) {
            return false;
        }

        if (on_progress) {
            const int pct = file_count > 0
                                ? static_cast<int>((static_cast<double>(i) /
                                                    static_cast<double>(file_count)) *
                                                   static_cast<double>(kExtractProgressMax))
                                : kExtractProgressMax;
            on_progress(pct, "Extracting " + normalized_rel);
        }

        const std::string dest_file = staging_dir + "/" + normalized_rel;
        const std::string dest_parent = ParentDirectory(dest_file);
        const bool inside_staging =
            dest_parent == staging_dir ||
            (dest_parent.size() > staging_dir.size() &&
             dest_parent.compare(0, staging_dir.size(), staging_dir) == 0 &&
             dest_parent[staging_dir.size()] == '/');
        if (dest_parent.empty() || !inside_staging) {
            out_error = "Payload entry escapes staging directory: " + rel_raw;
            return false;
        }
        if (dest_parent != staging_dir &&
            !CreateDirectoriesRecursive(dest_parent, out_error)) {
            return false;
        }

        const bool executable =
            StartsWith(normalized_rel, "bin/") || EndsWith(normalized_rel, ".sh") ||
            EndsWith(normalized_rel, ".run");
        const mode_t mode = executable ? 0755 : 0644;
        const int fd = ::open(dest_file.c_str(),
                              O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC,
                              0600);
        if (fd < 0) {
            out_error = ErrnoMessage("Failed to open destination file for writing", dest_file);
            return false;
        }
        if (::fchmod(fd, mode) != 0) {
            out_error = ErrnoMessage("Failed to set permissions on", dest_file);
            ::close(fd);
            return false;
        }
        bool cancelled = false;
        const bool wrote = WriteAllFd(fd, file_bytes, file_size, is_cancelled,
                                      cancelled);
        const int close_result = ::close(fd);
        if (!wrote) {
            if (cancelled) {
                out_cancelled = true;
                return false;
            }
            out_error = ErrnoMessage("Failed while writing extracted file", dest_file);
            return false;
        }
        if (close_result != 0) {
            out_error = ErrnoMessage("Failed to close extracted file", dest_file);
            return false;
        }
    }
    if (offset != size) {
        out_error = "Installer payload contains unexpected trailing data.";
        return false;
    }

    if (is_cancelled && is_cancelled()) {
        out_cancelled = true;
        return false;
    }

    // Commit: replace an existing installation via a same-parent backup rename,
    // or install into a missing/empty destination directly.
    if (!root_exists) {
        if (::chmod(staging_dir.c_str(), 0755) != 0) {
            out_error = ErrnoMessage("Failed to set permissions on staging directory", staging_dir);
            return false;
        }
        if (::rename(staging_dir.c_str(), canonical_root.c_str()) != 0) {
            out_error = ErrnoMessage("Failed to move installed files into", canonical_root);
            return false;
        }
        guard.committed = true;
        return true;
    }

    if (root_empty) {
        if (::rmdir(canonical_root.c_str()) != 0) {
            out_error = ErrnoMessage("Failed to prepare empty installation directory", canonical_root);
            return false;
        }
        if (::chmod(staging_dir.c_str(), 0755) != 0) {
            out_error = ErrnoMessage("Failed to set permissions on staging directory", staging_dir);
            return false;
        }
        if (::rename(staging_dir.c_str(), canonical_root.c_str()) != 0) {
            out_error = ErrnoMessage("Failed to move installed files into", canonical_root);
            // Best-effort restore of the empty directory that existed before.
            ::mkdir(canonical_root.c_str(), 0755);
            return false;
        }
        guard.committed = true;
        return true;
    }

    // Existing installation: move it aside, move the new tree in, then delete
    // the old tree without following symlinks.
    std::string backup_path;
    for (int attempt = 0; attempt < 100; ++attempt) {
        backup_path = parent + "/.nirqoba-old-" + std::to_string(::getpid()) +
                      "-" + std::to_string(attempt);
        struct stat probe {};
        int probe_err = 0;
        if (!LstatPath(backup_path, probe, probe_err)) {
            if (probe_err == ENOENT) break;
        }
        backup_path.clear();
    }
    if (backup_path.empty()) {
        out_error = "Failed to allocate a backup path for replacing the existing installation.";
        return false;
    }
    if (::rename(canonical_root.c_str(), backup_path.c_str()) != 0) {
        out_error = ErrnoMessage("Failed to move existing installation aside", canonical_root);
        return false;
    }
    if (::chmod(staging_dir.c_str(), 0755) != 0) {
        const int saved = errno;
        std::string ignored;
        ::rename(backup_path.c_str(), canonical_root.c_str());
        out_error = ErrnoMessage("Failed to set permissions on staging directory", staging_dir);
        (void)saved;
        return false;
    }
    if (::rename(staging_dir.c_str(), canonical_root.c_str()) != 0) {
        out_error = ErrnoMessage("Failed to move installed files into", canonical_root);
        std::string ignored;
        ::rename(backup_path.c_str(), canonical_root.c_str());
        return false;
    }
    guard.committed = true;
    std::string cleanup_error;
    if (!RemoveTreeNoFollow(backup_path, cleanup_error)) {
        // The new installation is in place; a leftover backup is not fatal.
    }
    return true;
}

// ---------------------------------------------------------------------------
// PATH integration
// ---------------------------------------------------------------------------

bool AddToPath(const std::string& bin_dir, bool per_user, std::string& out_error) {
    out_error.clear();
    if (bin_dir.empty() || bin_dir.front() != '/') {
        out_error = "Internal error: invalid bin directory for PATH setup.";
        return false;
    }
    if (per_user) {
        const std::string home = GetHomeDirectory();
        if (home.empty()) {
            out_error = "Cannot determine the current user's home directory.";
            return false;
        }
        const std::string local_bin = TrimTrailingSlashes(home) + "/.local/bin";
        if (!CreateDirectoriesRecursive(local_bin, out_error)) return false;
        if (!ForceSymlink(local_bin + "/nirqoba", bin_dir + "/nirqoba", out_error)) {
            return false;
        }
        // Put the standard per-user bin directory (~/.local/bin) on PATH. The
        // nirqoba entry there is a symlink into this installation.
        const std::string profile = TrimTrailingSlashes(home) + "/.profile";
        if (!UpsertManagedPathBlock(profile, local_bin, out_error)) return false;
        const std::string bashrc = TrimTrailingSlashes(home) + "/.bashrc";
        if (!UpsertManagedPathBlock(bashrc, local_bin, out_error)) return false;
        const std::string zshrc = TrimTrailingSlashes(home) + "/.zshrc";
        struct stat st {};
        int err = 0;
        if (LstatPath(zshrc, st, err)) {
            if (!UpsertManagedPathBlock(zshrc, local_bin, out_error)) return false;
        }
        return true;
    }

    // System-wide PATH configuration.
    const std::string profile_dir = "/etc/profile.d";
    if (!CreateDirectoriesRecursive(profile_dir, out_error)) return false;
    const std::string escaped = EscapeShellDoubleQuoted(bin_dir);
    std::string script;
    script += "# Managed by the Nirqoba installer.\n";
    script += "case \":$PATH:\" in\n";
    script += "    *\":";
    script += escaped;
    script += ":\"*) ;;\n";
    script += "    *) export PATH=\"";
    script += escaped;
    script += ":$PATH\" ;;\n";
    script += "esac\n";
    if (!WriteWholeFile(profile_dir + "/nirqoba.sh", script, 0644, out_error)) {
        return false;
    }
    if (!ForceSymlink("/usr/local/bin/nirqoba", bin_dir + "/nirqoba", out_error)) {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Uninstaller registration
// ---------------------------------------------------------------------------

std::string ShellSingleQuote(const std::string& value) {
    std::string out = "'";
    for (char ch : value) {
        if (ch == '\'') {
            out += "'\\''";
        } else {
            out.push_back(ch);
        }
    }
    out.push_back('\'');
    return out;
}

std::string MakeUninstallerScript(const std::string& install_root) {
    const std::string quoted_root = ShellSingleQuote(install_root);
    std::string script;
    script += "#!/bin/sh\n";
    script += "# Generated by the Nirqoba installer. Removes this installation.\n";
    script += "set -eu\n";
    script += "ROOT=" + quoted_root + "\n";
    script += "ASSUME_YES=0\n";
    script += "[ \"${1:-}\" = \"--yes\" ] && ASSUME_YES=1\n";
    script += "case \"$ROOT\" in\n";
    script += "    \"\"|\"/\"|\"/bin\"|\"/usr\"|\"/usr/local\"|\"/opt\"|\"/home\"|\"/tmp\"|\"/etc\"|\"/var\")\n";
    script += "        echo \"Refusing to uninstall from an unsafe path: $ROOT\" >&2\n";
    script += "        exit 1\n";
    script += "        ;;\n";
    script += "esac\n";
    script += "if [ \"$(id -u)\" -ne 0 ]; then\n";
    script += "    case \"$ROOT\" in\n";
    script += "        /opt/*|/usr/*|/var/*|/etc/*)\n";
    script += "            echo \"This system-wide installation must be removed with administrator privileges (sudo \\\"$0\\\").\" >&2\n";
    script += "            exit 1\n";
    script += "            ;;\n";
    script += "    esac\n";
    script += "fi\n";
    script += "if [ ! -f \"$ROOT/bin/nirqoba\" ] || [ ! -d \"$ROOT/lib/std\" ]; then\n";
    script += "    echo \"Refusing to uninstall: '$ROOT' does not look like a Nirqoba installation.\" >&2\n";
    script += "    exit 1\n";
    script += "fi\n";
    script += "if [ \"$ASSUME_YES\" -ne 1 ]; then\n";
    script += "    if command -v zenity >/dev/null 2>&1 && [ -n \"${DISPLAY:-}${WAYLAND_DISPLAY:-}\" ]; then\n";
    script += "        zenity --question --title=\"Uninstall Nirqoba\" --text=\"Remove Nirqoba from $ROOT?\" || exit 0\n";
    script += "    elif [ -r /dev/tty ]; then\n";
    script += "        printf 'Remove Nirqoba from %s? [y/N] ' \"$ROOT\" > /dev/tty\n";
    script += "        answer=n\n";
    script += "        read -r answer < /dev/tty || answer=n\n";
    script += "        case \"$answer\" in\n";
    script += "            y|Y|yes|YES) ;;\n";
    script += "            *) exit 0 ;;\n";
    script += "        esac\n";
    script += "    else\n";
    script += "        echo \"Use --yes to confirm uninstallation.\" >&2\n";
    script += "        exit 1\n";
    script += "    fi\n";
    script += "fi\n";
    script += "remove_path_block() {\n";
    script += "    file=\"$1\"\n";
    script += "    [ -f \"$file\" ] || return 0\n";
    script += "    tmp=\"${file}.nirqoba-uninstall.$$\"\n";
    script += "    if awk '\n";
    script += "        BEGIN { skip = 0 }\n";
    script += "        /^# >>> Nirqoba PATH >>>$/ { skip = 1; next }\n";
    script += "        /^# <<< Nirqoba PATH <<<$/ { skip = 0; next }\n";
    script += "        skip == 0 { print }\n";
    script += "    ' \"$file\" > \"$tmp\"; then\n";
    script += "        mv \"$tmp\" \"$file\" 2>/dev/null || rm -f \"$tmp\"\n";
    script += "    else\n";
    script += "        rm -f \"$tmp\"\n";
    script += "    fi\n";
    script += "}\n";
    script += "remove_path_block \"$HOME/.profile\"\n";
    script += "remove_path_block \"$HOME/.bashrc\"\n";
    script += "[ -f \"$HOME/.zshrc\" ] && remove_path_block \"$HOME/.zshrc\"\n";
    script += "EXPECTED_BIN=\"$ROOT/bin/nirqoba\"\n";
    script += "for link in \"$HOME/.local/bin/nirqoba\" \"/usr/local/bin/nirqoba\"; do\n";
    script += "    if [ -L \"$link\" ] && [ \"$(readlink \"$link\" 2>/dev/null || true)\" = \"$EXPECTED_BIN\" ]; then\n";
    script += "        rm -f \"$link\" 2>/dev/null || true\n";
    script += "    fi\n";
    script += "done\n";
    script += "rm -f \"/etc/profile.d/nirqoba.sh\" 2>/dev/null || true\n";
    script += "rm -f \"${XDG_DATA_HOME:-$HOME/.local/share}/applications/nirqoba-uninstall.desktop\" 2>/dev/null || true\n";
    script += "rm -f \"/usr/local/share/applications/nirqoba-uninstall.desktop\" 2>/dev/null || true\n";
    script += "rm -rf -- \"$ROOT\"\n";
    script += "echo \"Nirqoba has been removed from $ROOT.\"\n";
    return script;
}

std::string MakeDesktopEntry(const std::string& install_root) {
    const std::string root = TrimTrailingSlashes(install_root);
    const std::string exec_path =
        "\"" + EscapeDesktopExecArgument(root + "/uninstall.sh") + "\"";
    std::string entry;
    entry += "[Desktop Entry]\n";
    entry += "Type=Application\n";
    entry += "Name=Uninstall Nirqoba\n";
    entry += "Comment=Remove the Nirqoba compiler from this computer\n";
    entry += "Exec=" + exec_path + "\n";
    entry += "Terminal=true\n";
    entry += "Categories=Development;\n";
    return entry;
}

bool RegisterUninstaller(const std::string& canonical_root, bool per_user,
                         std::string& out_error) {
    out_error.clear();
    const std::string root = TrimTrailingSlashes(canonical_root);
    const std::string script = MakeUninstallerScript(root);
    if (!WriteWholeFile(root + "/uninstall.sh", script, 0755, out_error)) {
        return false;
    }

    std::string applications_dir;
    if (per_user) {
        const std::string home = GetHomeDirectory();
        if (home.empty()) {
            out_error = "Cannot determine the current user's home directory.";
            return false;
        }
        const char* xdg_data = std::getenv("XDG_DATA_HOME");
        if (xdg_data && *xdg_data) {
            applications_dir = TrimTrailingSlashes(xdg_data) + "/applications";
        } else {
            applications_dir = TrimTrailingSlashes(home) + "/.local/share/applications";
        }
    } else {
        applications_dir = "/usr/local/share/applications";
    }
    if (!CreateDirectoriesRecursive(applications_dir, out_error)) return false;
    if (!WriteWholeFile(applications_dir + "/nirqoba-uninstall.desktop",
                        MakeDesktopEntry(root), 0644, out_error)) {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Full install workflow
// ---------------------------------------------------------------------------

InstallOutcome InstallNirqoba(const uint8_t* payload, size_t payload_size,
                              const InstallOptions& options,
                              const ProgressCallback& on_progress,
                              const CancelCallback& is_cancelled,
                              std::string& out_error) {
    out_error.clear();

    // Resolve and validate the destination before extraction so PATH setup and
    // uninstaller registration always receive the same canonical root the files
    // were written to (including symlink normalization and trailing slashes).
    std::string canonical_root;
    if (!ValidateInstallRootDirectory(options.install_root, canonical_root,
                                      out_error)) {
        return InstallOutcome::Failed;
    }

    bool cancelled = false;
    if (!ExtractPayloadToDirectory(payload, payload_size, canonical_root,
                                   on_progress, is_cancelled, out_error,
                                   cancelled)) {
        return cancelled ? InstallOutcome::Cancelled : InstallOutcome::Failed;
    }

    if (is_cancelled && is_cancelled()) {
        return InstallOutcome::Cancelled;
    }

    if (options.add_to_path) {
        if (on_progress) {
            on_progress(86, "Adding Nirqoba to environment PATH...");
        }
        if (!AddToPath(canonical_root + "/bin", options.per_user, out_error)) {
            out_error = "Installation files were extracted, but updating the "
                        "environment PATH failed: " + out_error;
            return InstallOutcome::Failed;
        }
    }

    if (is_cancelled && is_cancelled()) {
        return InstallOutcome::Cancelled;
    }

    if (on_progress) {
        on_progress(94, "Registering system uninstaller...");
    }
    if (!RegisterUninstaller(canonical_root, options.per_user, out_error)) {
        out_error = "Installation files were extracted, but registering the "
                    "uninstaller failed: " + out_error;
        return InstallOutcome::Failed;
    }

    if (is_cancelled && is_cancelled()) {
        return InstallOutcome::Cancelled;
    }

    if (options.run_sanity_check) {
        std::string summary;
        std::string sanity_error;
        auto sanityProgress = [&](int percent, const std::string& status) {
            if (!on_progress) return;
            int mapped = 94 + (percent * 5) / 100;
            if (mapped > 99) mapped = 99;
            on_progress(mapped, status);
        };
        const bool sane = RunSanityChecks(canonical_root, sanityProgress,
                                          is_cancelled, summary, sanity_error);
        if (is_cancelled && is_cancelled()) {
            return InstallOutcome::Cancelled;
        }
        if (!sane) {
            out_error = "Installation files were extracted, but the feature "
                        "sanity check failed: " + sanity_error;
            if (!summary.empty()) {
                out_error += "\n" + summary;
            }
            return InstallOutcome::Failed;
        }
    }

    if (on_progress) {
        on_progress(100, "Installation completed successfully!");
    }
    return InstallOutcome::Completed;
}

}  // namespace nirqo::installer
