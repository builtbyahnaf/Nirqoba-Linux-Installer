// =============================================================================
// Nirqoba Linux Installer - Installation Engine Self-Test
// Exercises payload validation, safe extraction, PATH integration, uninstaller
// generation/execution, and symlink-safe deletion in an isolated temp tree.
// =============================================================================
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "installer_engine.hpp"

using namespace nirqo::installer;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::cerr << "FAIL line " << __LINE__ << ": " #cond << "\n";     \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define CHECK_MSG(cond, what)                                                \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::cerr << "FAIL line " << __LINE__ << ": " #cond << " ["      \
                      << (what) << "]\n";                                    \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

struct Entry {
    std::string path;
    std::string data;
};

void AppendU16(std::vector<uint8_t>& out, uint16_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFF));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xFF));
}

void AppendU32(std::vector<uint8_t>& out, uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<uint8_t>((value >> (8 * i)) & 0xFF));
    }
}

std::vector<uint8_t> BuildPayload(const std::vector<Entry>& entries) {
    std::vector<uint8_t> out = {'N', 'R', 'Q', 'B'};
    AppendU32(out, static_cast<uint32_t>(entries.size()));
    for (const Entry& entry : entries) {
        AppendU16(out, static_cast<uint16_t>(entry.path.size()));
        out.insert(out.end(), entry.path.begin(), entry.path.end());
        AppendU32(out, static_cast<uint32_t>(entry.data.size()));
        out.insert(out.end(), entry.data.begin(), entry.data.end());
    }
    return out;
}

bool ReadFile(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) return false;
    out.assign(std::istreambuf_iterator<char>(f),
               std::istreambuf_iterator<char>());
    return true;
}

bool Exists(const std::string& path) {
    struct stat st {};
    return ::lstat(path.c_str(), &st) == 0;
}

bool IsExecutableFile(const std::string& path) {
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    return (st.st_mode & 0777) == 0755;
}

bool IsRegular0644(const std::string& path) {
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    return (st.st_mode & 0777) == 0644;
}

int CountOccurrences(const std::string& haystack, const std::string& needle) {
    int count = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

bool WriteFile(const std::string& path, const std::string& content) {
    std::ofstream f(path, std::ios::binary);
    if (!f.good()) return false;
    f << content;
    return f.good();
}

void TestPathValidation() {
    std::string out;
    std::string err;

    CHECK(ValidateRelativePayloadPath("bin/nirqoba", out, err));
    CHECK(out == "bin/nirqoba");
    CHECK(ValidateRelativePayloadPath("lib\\std\\a.nrqba", out, err));
    CHECK(out == "lib/std/a.nrqba");
    CHECK(ValidateRelativePayloadPath("docs/space name.txt", out, err));

    const char* bad_paths[] = {
        "",
        "/abs/path",
        "\\abs\\path",
        "../escape",
        "a/../b",
        "a/./b",
        "a//b",
        "a/",
        "a\\",
        "a\x7f" "b",
        "\xC0\xAF",  // overlong UTF-8 encoding of '/'
    };
    for (const char* bad : bad_paths) {
        out = "sentinel";
        err.clear();
        CHECK_MSG(!ValidateRelativePayloadPath(bad, out, err),
                  std::string("accepted bad path: ") + bad);
        CHECK(out.empty());
    }
    std::string with_nul("bin/nir");
    with_nul.push_back('\0');
    with_nul += "qoba";
    CHECK(!ValidateRelativePayloadPath(with_nul, out, err));

    std::string dest;
    CHECK(ValidateAndResolvePayloadPath("/opt/nirqoba", "bin/nirqoba", dest, err));
    CHECK(dest == "/opt/nirqoba/bin/nirqoba");
    CHECK(!ValidateAndResolvePayloadPath("/", "bin/nirqoba", dest, err));
    CHECK(!ValidateAndResolvePayloadPath("/opt/nirqoba", "../x", dest, err));
    CHECK(!ValidateAndResolvePayloadPath("relative", "bin/nirqoba", dest, err));
}

void TestPayloadInspection() {
    const std::vector<Entry> entries = {
        {"bin/nirqoba", "fake-elf"},
        {"lib/std/x.nrqba", "module x"},
        {"share/run.sh", "echo hi"},
    };
    std::vector<uint8_t> payload = BuildPayload(entries);
    PayloadInfo info;
    std::string err;
    CHECK(InspectPayload(payload.data(), payload.size(), &info, err));
    CHECK(info.file_count == 3);
    CHECK(info.total_bytes == 8 + 8 + 7);

    std::vector<uint8_t> bad_magic = payload;
    bad_magic[0] = 'X';
    CHECK(!InspectPayload(bad_magic.data(), bad_magic.size(), &info, err));

    std::vector<uint8_t> truncated(payload.begin(), payload.end() - 2);
    CHECK(!InspectPayload(truncated.data(), truncated.size(), &info, err));

    std::vector<uint8_t> trailing = payload;
    trailing.push_back(0);
    CHECK(!InspectPayload(trailing.data(), trailing.size(), &info, err));

    std::vector<uint8_t> zero_count = {'N', 'R', 'Q', 'B', 0, 0, 0, 0};
    CHECK(!InspectPayload(zero_count.data(), zero_count.size(), &info, err));

    std::vector<uint8_t> traversal =
        BuildPayload({{"../evil.txt", "oops"}});
    CHECK(!InspectPayload(traversal.data(), traversal.size(), &info, err));

    CHECK(!InspectPayload(nullptr, 0, &info, err));
}

void TestExtraction(const std::string& base) {
    const std::string root = base + "/install";
    const std::vector<Entry> payload_entries = {
        {"bin/nirqoba", "#!/bin/sh\necho fake compiler\n"},
        {"lib/std/result.nrqba", "module result"},
        {"share/tool.sh", "echo tool"},
    };
    const std::vector<uint8_t> payload = BuildPayload(payload_entries);

    std::string err;
    bool cancelled = false;
    int last_progress = -1;
    bool saw_extract_status = false;
    const bool ok = ExtractPayloadToDirectory(
        payload.data(), payload.size(), root,
        [&](int percent, const std::string& status) {
            last_progress = percent;
            if (status.rfind("Extracting ", 0) == 0) saw_extract_status = true;
        },
        nullptr, err, cancelled);
    CHECK_MSG(ok, err);
    CHECK(!cancelled);
    CHECK(saw_extract_status);
    CHECK(last_progress >= 0 && last_progress <= kExtractProgressMax);

    std::string content;
    CHECK(ReadFile(root + "/bin/nirqoba", content));
    CHECK(content == payload_entries[0].data);
    CHECK(IsExecutableFile(root + "/bin/nirqoba"));
    CHECK(ReadFile(root + "/lib/std/result.nrqba", content));
    CHECK(content == "module result");
    CHECK(IsRegular0644(root + "/lib/std/result.nrqba"));
    CHECK(IsExecutableFile(root + "/share/tool.sh"));
    CHECK(!Exists(base + "/.nirqoba-old-0"));

    // Reinstall over an existing installation replaces files and removes stale
    // files from the previous version.
    const std::vector<Entry> v2 = {
        {"bin/nirqoba", "v2-compiler"},
        {"lib/std/new.nrqba", "module new"},
    };
    const std::vector<uint8_t> payload_v2 = BuildPayload(v2);
    CHECK_MSG(ExtractPayloadToDirectory(payload_v2.data(), payload_v2.size(),
                                        root, nullptr, nullptr, err, cancelled),
              err);
    CHECK(!cancelled);
    CHECK(ReadFile(root + "/bin/nirqoba", content));
    CHECK(content == "v2-compiler");
    CHECK(Exists(root + "/lib/std/new.nrqba"));
    CHECK(!Exists(root + "/lib/std/result.nrqba"));
    CHECK(!Exists(root + "/share/tool.sh"));

    // Installing into a non-empty unrelated directory must fail.
    const std::string unrelated = base + "/unrelated";
    CHECK(::mkdir(unrelated.c_str(), 0755) == 0);
    CHECK(WriteFile(unrelated + "/keep.txt", "keep"));
    CHECK(!ExtractPayloadToDirectory(payload.data(), payload.size(), unrelated,
                                     nullptr, nullptr, err, cancelled));
    CHECK(err.find("not empty") != std::string::npos);
    CHECK(Exists(unrelated + "/keep.txt"));

    // Empty existing directory is accepted.
    const std::string empty_dir = base + "/empty-target";
    CHECK(::mkdir(empty_dir.c_str(), 0755) == 0);
    CHECK_MSG(ExtractPayloadToDirectory(payload.data(), payload.size(), empty_dir,
                                        nullptr, nullptr, err, cancelled),
              err);
    CHECK(Exists(empty_dir + "/bin/nirqoba"));

    // Cancellation before extraction leaves no partial installation behind.
    const std::string cancelled_root = base + "/cancelled";
    bool cancel_now = true;
    const bool cancel_ok = ExtractPayloadToDirectory(
        payload.data(), payload.size(), cancelled_root, nullptr,
        [&]() { return cancel_now; }, err, cancelled);
    CHECK(!cancel_ok);
    CHECK(cancelled);
    CHECK(!Exists(cancelled_root));

    // Cancellation after the first file is written must clean up staging.
    const std::string cancelled_mid = base + "/cancelled-mid";
    int calls = 0;
    const bool cancel_mid_ok = ExtractPayloadToDirectory(
        payload.data(), payload.size(), cancelled_mid, nullptr,
        [&]() { return ++calls >= 2; }, err, cancelled);
    CHECK(!cancel_mid_ok);
    CHECK(cancelled);
    CHECK(!Exists(cancelled_mid));

    // Symlink as the installation root must be rejected.
    const std::string real_target = base + "/real-target";
    CHECK(::mkdir(real_target.c_str(), 0755) == 0);
    const std::string link_root = base + "/link-root";
    CHECK(::symlink(real_target.c_str(), link_root.c_str()) == 0);
    std::string canonical;
    CHECK(!ValidateInstallRootDirectory(link_root, canonical, err));
    CHECK(err.find("symbolic link") != std::string::npos);
    CHECK(!ExtractPayloadToDirectory(payload.data(), payload.size(), link_root,
                                     nullptr, nullptr, err, cancelled));
    CHECK(!Exists(real_target + "/bin/nirqoba"));

    // Relative and protected roots are rejected.
    CHECK(!ValidateInstallRootDirectory("relative/root", canonical, err));
    CHECK(!ValidateInstallRootDirectory("/", canonical, err));
}

void TestRemoveTreeNoFollow(const std::string& base) {
    const std::string outside = base + "/outside";
    const std::string tree = base + "/tree";
    CHECK(::mkdir(outside.c_str(), 0755) == 0);
    CHECK(WriteFile(outside + "/keep.txt", "keep"));
    CHECK(::mkdir(tree.c_str(), 0755) == 0);
    CHECK(::mkdir((tree + "/sub").c_str(), 0755) == 0);
    CHECK(WriteFile(tree + "/sub/file.txt", "x"));
    CHECK(::symlink(outside.c_str(), (tree + "/link-out").c_str()) == 0);

    std::string err;
    CHECK_MSG(RemoveTreeNoFollow(tree, err), err);
    CHECK(!Exists(tree));
    CHECK(Exists(outside + "/keep.txt"));
    CHECK(RemoveTreeNoFollow(base + "/does-not-exist", err));
}

void TestQuotingAndScripts() {
    CHECK(ShellSingleQuote("/opt/nirqoba") == "'/opt/nirqoba'");
    CHECK(ShellSingleQuote("/tmp/a b") == "'/tmp/a b'");
    CHECK(ShellSingleQuote("it's") == "'it'\\''s'");

    const std::string script = MakeUninstallerScript("/opt/nirqoba");
    CHECK(script.rfind("#!/bin/sh\n", 0) == 0);
    CHECK(script.find("ROOT='/opt/nirqoba'") != std::string::npos);
    CHECK(script.find("Refusing to uninstall from an unsafe path") != std::string::npos);
    CHECK(script.find("--yes") != std::string::npos);
    CHECK(script.find("rm -rf -- \"$ROOT\"") != std::string::npos);

    const std::string tricky = MakeUninstallerScript("/tmp/a'b c");
    CHECK(tricky.find("ROOT='/tmp/a'\\''b c'") != std::string::npos);

    const std::string entry = MakeDesktopEntry("/opt/nirqoba");
    CHECK(entry.find("[Desktop Entry]") != std::string::npos);
    CHECK(entry.find("Exec=\"/opt/nirqoba/uninstall.sh\"") != std::string::npos);
    CHECK(entry.find("Terminal=true") != std::string::npos);

    const std::string spaced_entry = MakeDesktopEntry("/tmp/a b$");
    CHECK(spaced_entry.find("Exec=\"/tmp/a b\\$") != std::string::npos ||
          spaced_entry.find("Exec=\"/tmp/a b") != std::string::npos);
}

void TestFullPerUserInstall(const std::string& base) {
    const std::string home = base + "/home";
    const std::string root = base + "/user-install";
    const std::string xdg_data = base + "/xdg-data";
    CHECK(::mkdir(home.c_str(), 0755) == 0);
    CHECK(::mkdir(xdg_data.c_str(), 0755) == 0);
    CHECK(::setenv("HOME", home.c_str(), 1) == 0);
    CHECK(::setenv("XDG_DATA_HOME", xdg_data.c_str(), 1) == 0);

    // Pre-existing user rc files, including content that must be preserved.
    CHECK(WriteFile(home + "/.profile", "# user profile\nexport KEEP_PROFILE=1\n"));
    CHECK(WriteFile(home + "/.bashrc", "alias ll='ls -l'\n"));
    CHECK(WriteFile(home + "/.zshrc", "export KEEP_ZSH=1\n"));
    CHECK(::chmod((home + "/.profile").c_str(), 0600) == 0);

    CHECK(GetDefaultInstallRoot(true) == home + "/.local/share/nirqoba");
    CHECK(GetDefaultInstallRoot(false) == "/opt/nirqoba");

    const std::vector<uint8_t> payload = BuildPayload({
        {"bin/nirqoba", "fake-linux-compiler"},
        {"lib/std/result.nrqba", "module result"},
    });

    InstallOptions options;
    options.install_root = root;
    options.add_to_path = true;
    options.per_user = true;
    options.version = "test";

    std::vector<int> progress_values;
    std::string err;
    const InstallOutcome outcome = InstallNirqoba(
        payload.data(), payload.size(), options,
        [&](int percent, const std::string&) { progress_values.push_back(percent); },
        nullptr, err);
    CHECK_MSG(outcome == InstallOutcome::Completed, err);
    CHECK(!progress_values.empty());
    CHECK(progress_values.back() == 100);

    // Installed tree + uninstaller.
    CHECK(IsExecutableFile(root + "/bin/nirqoba"));
    CHECK(IsExecutableFile(root + "/uninstall.sh"));
    std::string uninstaller;
    CHECK(ReadFile(root + "/uninstall.sh", uninstaller));
    CHECK(uninstaller.find("ROOT='" + root + "'") != std::string::npos);

    // Desktop entry.
    const std::string desktop = xdg_data + "/applications/nirqoba-uninstall.desktop";
    std::string desktop_content;
    CHECK(ReadFile(desktop, desktop_content));
    CHECK(desktop_content.find("Exec=\"" + root + "/uninstall.sh\"") != std::string::npos);

    // ~/.local/bin/nirqoba symlink.
    const std::string local_link = home + "/.local/bin/nirqoba";
    std::string link_target(4096, '\0');
    const ssize_t link_len = ::readlink(local_link.c_str(), &link_target[0],
                                        link_target.size() - 1);
    CHECK(link_len > 0);
    link_target.resize(static_cast<size_t>(link_len > 0 ? link_len : 0));
    CHECK(link_target == root + "/bin/nirqoba");

    // PATH blocks in the rc files, preserving existing content + mode.
    std::string profile, bashrc, zshrc;
    CHECK(ReadFile(home + "/.profile", profile));
    CHECK(ReadFile(home + "/.bashrc", bashrc));
    CHECK(ReadFile(home + "/.zshrc", zshrc));
    CHECK(profile.find("# >>> Nirqoba PATH >>>") != std::string::npos);
    CHECK(profile.find("KEEP_PROFILE=1") != std::string::npos);
    CHECK(profile.find(home + "/.local/bin") != std::string::npos);
    CHECK(bashrc.find("# >>> Nirqoba PATH >>>") != std::string::npos);
    CHECK(bashrc.find("alias ll='ls -l'") != std::string::npos);
    CHECK(zshrc.find("# >>> Nirqoba PATH >>>") != std::string::npos);
    CHECK(zshrc.find("KEEP_ZSH=1") != std::string::npos);
    struct stat profile_st {};
    CHECK(::stat((home + "/.profile").c_str(), &profile_st) == 0);
    CHECK((profile_st.st_mode & 0777) == 0600);

    // Reinstalling must not duplicate the managed PATH block.
    CHECK(InstallNirqoba(payload.data(), payload.size(), options, nullptr,
                         nullptr, err) == InstallOutcome::Completed);
    CHECK(ReadFile(home + "/.profile", profile));
    CHECK(CountOccurrences(profile, "# >>> Nirqoba PATH >>>") == 1);
    CHECK(ReadFile(home + "/.bashrc", bashrc));
    CHECK(CountOccurrences(bashrc, "# >>> Nirqoba PATH >>>") == 1);

    // Run the generated uninstaller non-interactively and verify cleanup.
    const std::string command = "/bin/sh '" + root + "/uninstall.sh' --yes >/dev/null 2>&1";
    const int rc = std::system(command.c_str());
    CHECK_MSG(rc == 0, "uninstaller exit code " + std::to_string(rc));
    CHECK(!Exists(root));
    CHECK(!Exists(local_link));
    CHECK(!Exists(desktop));
    CHECK(ReadFile(home + "/.profile", profile));
    CHECK(profile.find("# >>> Nirqoba PATH >>>") == std::string::npos);
    CHECK(profile.find("KEEP_PROFILE=1") != std::string::npos);
    CHECK(ReadFile(home + "/.bashrc", bashrc));
    CHECK(bashrc.find("# >>> Nirqoba PATH >>>") == std::string::npos);
    CHECK(bashrc.find("alias ll='ls -l'") != std::string::npos);
    CHECK(ReadFile(home + "/.zshrc", zshrc));
    CHECK(zshrc.find("# >>> Nirqoba PATH >>>") == std::string::npos);
    CHECK(zshrc.find("KEEP_ZSH=1") != std::string::npos);
}

}  // namespace

int main() {
    char base_template[] = "/tmp/nirqoba-installer-selftest-XXXXXX";
    char* base_c = ::mkdtemp(base_template);
    if (!base_c) {
        std::perror("mkdtemp");
        return 1;
    }
    const std::string base(base_c);

    // Preserve the caller's environment; the per-user install test provisions
    // an isolated HOME and XDG_DATA_HOME so a failure cannot touch real files.
    const std::string saved_home = std::getenv("HOME") ? std::getenv("HOME") : "";
    const std::string saved_xdg_data =
        std::getenv("XDG_DATA_HOME") ? std::getenv("XDG_DATA_HOME") : "";
    const bool had_home = std::getenv("HOME") != nullptr;
    const bool had_xdg_data = std::getenv("XDG_DATA_HOME") != nullptr;

    TestPathValidation();
    TestPayloadInspection();
    TestExtraction(base);
    TestRemoveTreeNoFollow(base);
    TestQuotingAndScripts();
    TestFullPerUserInstall(base);

    if (had_home) {
        ::setenv("HOME", saved_home.c_str(), 1);
    } else {
        ::unsetenv("HOME");
    }
    if (had_xdg_data) {
        ::setenv("XDG_DATA_HOME", saved_xdg_data.c_str(), 1);
    } else {
        ::unsetenv("XDG_DATA_HOME");
    }

    std::string cleanup_error;
    RemoveTreeNoFollow(base, cleanup_error);

    if (g_failures == 0) {
        std::cout << "engine_selftest: all checks passed\n";
        return 0;
    }
    std::cerr << "engine_selftest: " << g_failures << " check(s) failed\n";
    return 1;
}
