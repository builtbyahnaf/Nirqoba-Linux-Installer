// =============================================================================
// Nirqoba Linux Installer - Post-install feature sanity check
// =============================================================================
#include "installer_sanity.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "sanity_programs.hpp"

namespace nirqo::installer {
namespace {

struct ProcessResult {
    bool launched = false;
    bool timed_out = false;
    bool cancelled = false;
    int exit_code = -1;
    std::string out;
    std::string err;
};

std::string ErrnoText(const char* what, int err) {
    return std::string(what) + ": " + std::strerror(err);
}

double NowMs() {
    using namespace std::chrono;
    return duration_cast<duration<double, std::milli>>(
               steady_clock::now().time_since_epoch())
        .count();
}

void SetFdFlags(int fd) {
    const int flags = ::fcntl(fd, F_GETFD, 0);
    if (flags >= 0) ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
    const int status = ::fcntl(fd, F_GETFL, 0);
    if (status >= 0) ::fcntl(fd, F_SETFL, status | O_NONBLOCK);
}

void CloseFd(int& fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

void AppendLimited(std::string& target, const char* data, size_t size) {
    constexpr size_t kMaxCapture = 1024 * 1024;
    if (target.size() >= kMaxCapture) return;
    const size_t room = kMaxCapture - target.size();
    target.append(data, std::min(room, size));
}

void KillProcessGroup(pid_t pid) {
    if (pid <= 0) return;
    if (::kill(-pid, SIGKILL) != 0) {
        ::kill(pid, SIGKILL);
    }
}

// Runs argv in cwd, capturing stdout/stderr, with a wall-clock timeout and
// cancellation checks. The child gets its own process group so a timeout can
// terminate the whole compiler/linker or test process tree.
bool RunProcess(const std::vector<std::string>& args,
                const std::string& cwd, int timeout_ms,
                const CancelCallback& is_cancelled, ProcessResult& result,
                std::string& out_error) {
    out_error.clear();
    result = ProcessResult{};
    if (args.empty()) {
        out_error = "Internal error: empty command.";
        return false;
    }

    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe(out_pipe) != 0) {
        out_error = ErrnoText("Cannot create stdout pipe", errno);
        return false;
    }
    if (::pipe(err_pipe) != 0) {
        out_error = ErrnoText("Cannot create stderr pipe", errno);
        CloseFd(out_pipe[0]);
        CloseFd(out_pipe[1]);
        return false;
    }

    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const std::string& arg : args) {
        argv.push_back(const_cast<char*>(arg.c_str()));
    }
    argv.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) {
        out_error = ErrnoText("Cannot start process", errno);
        CloseFd(out_pipe[0]);
        CloseFd(out_pipe[1]);
        CloseFd(err_pipe[0]);
        CloseFd(err_pipe[1]);
        return false;
    }

    if (pid == 0) {
        ::setpgid(0, 0);
        const int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::close(devnull);
        }
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        if (!cwd.empty() && ::chdir(cwd.c_str()) != 0) {
            _exit(126);
        }
        ::execvp(argv[0], argv.data());
        _exit(127);
    }

    result.launched = true;
    CloseFd(out_pipe[1]);
    CloseFd(err_pipe[1]);
    SetFdFlags(out_pipe[0]);
    SetFdFlags(err_pipe[0]);

    int out_fd = out_pipe[0];
    int err_fd = err_pipe[0];
    int status = 0;
    bool reaped = false;
    bool terminate = false;
    const double deadline = NowMs() + static_cast<double>(timeout_ms);

    auto drain = [&](int& fd, std::string& target) {
        for (;;) {
            char buffer[8192];
            const ssize_t n = ::read(fd, buffer, sizeof(buffer));
            if (n > 0) {
                AppendLimited(target, buffer, static_cast<size_t>(n));
                continue;
            }
            if (n == 0) {
                CloseFd(fd);
            } else if (errno == EINTR) {
                continue;
            } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            } else {
                CloseFd(fd);
            }
            break;
        }
    };

    while (true) {
        if (!reaped) {
            const pid_t waited = ::waitpid(pid, &status, WNOHANG);
            if (waited == pid) {
                reaped = true;
            } else if (waited < 0 && errno != EINTR) {
                reaped = true;
                status = 0;
            }
        }
        if (reaped && out_fd < 0 && err_fd < 0) break;

        if (is_cancelled && is_cancelled()) {
            result.cancelled = true;
            terminate = true;
            break;
        }
        const double now = NowMs();
        if (now >= deadline) {
            result.timed_out = true;
            terminate = true;
            break;
        }

        struct pollfd fds[2];
        int nfds = 0;
        int out_index = -1;
        int err_index = -1;
        if (out_fd >= 0) {
            fds[nfds].fd = out_fd;
            fds[nfds].events = POLLIN;
            fds[nfds].revents = 0;
            out_index = nfds++;
        }
        if (err_fd >= 0) {
            fds[nfds].fd = err_fd;
            fds[nfds].events = POLLIN;
            fds[nfds].revents = 0;
            err_index = nfds++;
        }
        int wait_ms = static_cast<int>(std::min(deadline - now, 50.0));
        if (wait_ms < 0) wait_ms = 0;
        const int ready = ::poll(nfds > 0 ? fds : nullptr, nfds, wait_ms);
        if (ready < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (out_index >= 0 && (fds[out_index].revents & (POLLIN | POLLHUP | POLLERR))) {
            drain(out_fd, result.out);
        }
        if (err_index >= 0 && (fds[err_index].revents & (POLLIN | POLLHUP | POLLERR))) {
            drain(err_fd, result.err);
        }
    }

    if (terminate) {
        KillProcessGroup(pid);
        while (!reaped) {
            const pid_t waited = ::waitpid(pid, &status, 0);
            if (waited == pid) {
                reaped = true;
            } else if (waited < 0 && errno != EINTR) {
                reaped = true;
            }
        }
    }
    CloseFd(out_fd);
    CloseFd(err_fd);

    if (result.cancelled || result.timed_out) {
        result.exit_code = -1;
        return true;
    }
    if (WIFEXITED(status)) {
        result.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        result.exit_code = 128 + WTERMSIG(status);
    } else {
        result.exit_code = -1;
    }
    return true;
}

std::string TrimForReport(const std::string& text, size_t max_length = 2000) {
    std::string cleaned;
    cleaned.reserve(std::min(text.size(), max_length));
    for (char ch : text) {
        if (ch == '\r') continue;
        if (ch == '\n') {
            cleaned += " | ";
        } else {
            cleaned.push_back(ch);
        }
    }
    while (!cleaned.empty() && (cleaned.back() == ' ' || cleaned.back() == '\t')) {
        cleaned.pop_back();
    }
    if (cleaned.size() > max_length) {
        cleaned = "..." + cleaned.substr(cleaned.size() - max_length);
    }
    return cleaned;
}

bool IsExecutableRegular(const std::string& path) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    return ::access(path.c_str(), X_OK) == 0;
}

bool IsRegularReadable(const std::string& path) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    return ::access(path.c_str(), R_OK) == 0;
}

bool WriteTextFile(const std::string& path, const std::string& content,
                   std::string& out_error) {
    const int fd = ::open(path.c_str(),
                          O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        out_error = std::string("Cannot write '") + path + "': " + std::strerror(errno);
        return false;
    }
    size_t offset = 0;
    while (offset < content.size()) {
        const ssize_t n = ::write(fd, content.data() + offset,
                                  content.size() - offset);
        if (n < 0) {
            if (errno == EINTR) continue;
            out_error = std::string("Cannot write '") + path + "': " + std::strerror(errno);
            ::close(fd);
            return false;
        }
        if (n == 0) {
            out_error = std::string("Cannot write '") + path + "': zero-byte write.";
            ::close(fd);
            return false;
        }
        offset += static_cast<size_t>(n);
    }
    if (::close(fd) != 0) {
        out_error = std::string("Cannot close '") + path + "': " + std::strerror(errno);
        return false;
    }
    return true;
}

struct TempDirGuard {
    std::string path;
    ~TempDirGuard() {
        if (!path.empty()) {
            std::string ignored;
            RemoveTreeNoFollow(path, ignored);
        }
    }
};

struct SanityCheck {
    const char* name;
    const char* source;
    const char* marker;
    std::vector<std::string> build_args;
    bool pass_font_path;
};

std::string CombinedOutput(const ProcessResult& result) {
    std::string combined = result.out;
    if (!result.err.empty()) {
        if (!combined.empty() && combined.back() != '\n') combined.push_back('\n');
        combined += result.err;
    }
    return combined;
}

}  // namespace

bool RunSanityChecks(const std::string& install_root,
                     const ProgressCallback& on_progress,
                     const CancelCallback& is_cancelled,
                     std::string& out_summary,
                     std::string& out_error) {
    out_summary.clear();
    out_error.clear();

    char resolved_buffer[4096] = {};
    if (!::realpath(install_root.c_str(), resolved_buffer)) {
        out_error = "Cannot resolve installation directory '" + install_root +
                    "': " + std::strerror(errno);
        return false;
    }
    const std::string root(resolved_buffer);
    const std::string compiler = root + "/bin/nirqoba";
    if (!IsExecutableRegular(compiler)) {
        out_error = "Installed compiler is missing or not executable: " + compiler;
        return false;
    }

    const char* required_assets[] = {
        "lib/libnirqoba_runtime.a",
        "lib/libnirqoba_runtime_debug.a",
        "lib/libnirqoba_sqlite.a",
        "lib/libnirqoba_image.a",
        "lib/libnirqoba_audio.a",
        "lib/libnirqoba_font.a",
        "share/fonts/selawk.ttf",
    };
    for (const char* relative : required_assets) {
        const std::string asset = root + "/" + relative;
        if (!IsRegularReadable(asset)) {
            out_error = "Installation is missing required component: " + asset;
            return false;
        }
    }
    const std::string stdlib_dir = root + "/lib/std";
    struct stat stdlib_st {};
    if (::stat(stdlib_dir.c_str(), &stdlib_st) != 0 ||
        !S_ISDIR(stdlib_st.st_mode)) {
        out_error = "Installation is missing the bundled standard library: " + stdlib_dir;
        return false;
    }

    char temp_template[] = "/tmp/nirqoba-sanity-XXXXXX";
    char* temp_c = ::mkdtemp(temp_template);
    if (!temp_c) {
        out_error = ErrnoText("Cannot create sanity-check temporary directory", errno);
        return false;
    }
    TempDirGuard temp_dir{std::string(temp_c)};

    const int total_steps = 11;
    int completed_steps = 0;
    auto report_progress = [&](const std::string& status) {
        if (!on_progress) return;
        const int percent = std::min(99, (completed_steps * 100) / total_steps);
        on_progress(percent, status);
    };
    auto check_cancelled = [&]() {
        return is_cancelled && is_cancelled();
    };

    std::string first_failure;
    int failure_count = 0;

    auto record_result = [&](const std::string& name, bool passed,
                             const std::string& detail) {
        if (passed) {
            out_summary += "[PASS] " + name + "\n";
        } else {
            ++failure_count;
            const std::string printable =
                detail.empty() ? std::string("failed") : TrimForReport(detail);
            out_summary += "[FAIL] " + name + ": " + printable + "\n";
            if (first_failure.empty()) {
                first_failure = name + ": " + detail;
            }
        }
        ++completed_steps;
    };

    // 1. The compiler itself must launch and identify itself.
    report_progress("Sanity check: compiler startup");
    {
        ProcessResult version_result;
        std::string run_error;
        const bool launched = RunProcess({compiler, "--version"}, temp_dir.path,
                                         30000, is_cancelled, version_result,
                                         run_error);
        if (check_cancelled()) {
            out_error = "Sanity check cancelled.";
            return false;
        }
        const std::string output = CombinedOutput(version_result);
        const bool passed = launched && !version_result.timed_out &&
                            !version_result.cancelled &&
                            version_result.exit_code == 0 &&
                            output.find("Nirqoba") != std::string::npos;
        std::string detail = run_error;
        if (detail.empty()) {
            if (version_result.timed_out) {
                detail = "compiler --version timed out";
            } else if (version_result.exit_code != 0) {
                detail = "compiler --version exited " +
                         std::to_string(version_result.exit_code) + ": " + output;
            } else if (output.find("Nirqoba") == std::string::npos) {
                detail = "unexpected compiler --version output: " + output;
            }
        }
        record_result("compiler", passed, detail);
    }

    const std::vector<SanityCheck> checks = {
        {"core-language", kSanityCoreLanguage, "SANITY:core-language:OK", {}, false},
        {"async-runtime", kSanityAsyncRuntime, "SANITY:async-runtime:OK", {}, false},
        {"stdlib-data", kSanityStdlibData, "SANITY:stdlib-data:OK", {}, false},
        {"stdlib-os", kSanityStdlibOs, "SANITY:stdlib-os:OK", {}, false},
        {"ffi", kSanityFfi, "SANITY:ffi:OK", {}, false},
        {"sqlite",
         kSanitySqlite,
         "SANITY:sqlite:OK",
         {"--link-lib", "nirqoba_sqlite"},
         false},
        {"image",
         kSanityImage,
         "SANITY:image:OK",
         {"--link-lib", "nirqoba_image"},
         false},
        {"audio",
         kSanityAudio,
         "SANITY:audio:OK",
         {"--link-lib", "nirqoba_audio"},
         false},
        {"font",
         kSanityFont,
         "SANITY:font:OK",
         {"--link-lib", "nirqoba_font"},
         true},
        {"debug-runtime", kSanityDebugRuntime, "SANITY:debug-runtime:OK",
         {"--debug-enabled"}, false},
    };

    for (const SanityCheck& check : checks) {
        if (check_cancelled()) {
            out_error = "Sanity check cancelled.";
            return false;
        }
        const std::string name(check.name);
        report_progress("Sanity check: " + name);

        const std::string source_name = "sanity_" + name + ".nrqba";
        const std::string exe_name = "sanity_" + name;
        const std::string source_path = temp_dir.path + "/" + source_name;
        const std::string exe_path = temp_dir.path + "/" + exe_name;
        std::string detail;

        if (!WriteTextFile(source_path, check.source, detail)) {
            record_result(name, false, detail);
            continue;
        }

        std::vector<std::string> build_command = {
            compiler, "build", source_name, "-o", exe_name,
        };
        for (const std::string& extra : check.build_args) {
            build_command.push_back(extra);
        }

        ProcessResult build_result;
        std::string run_error;
        const bool build_launched = RunProcess(
            build_command, temp_dir.path, 180000, is_cancelled, build_result,
            run_error);
        if (check_cancelled()) {
            out_error = "Sanity check cancelled.";
            return false;
        }
        if (!build_launched) {
            detail = "cannot start compiler: " + run_error;
            record_result(name, false, detail);
            continue;
        }
        if (build_result.timed_out) {
            detail = "compilation timed out";
            record_result(name, false, detail);
            continue;
        }
        if (build_result.exit_code != 0) {
            detail = "compilation failed (exit " +
                     std::to_string(build_result.exit_code) + "): " +
                     CombinedOutput(build_result);
            record_result(name, false, detail);
            continue;
        }
        if (!IsExecutableRegular(exe_path)) {
            detail = "compiler reported success but produced no executable";
            record_result(name, false, detail);
            continue;
        }

        std::vector<std::string> run_command = {exe_path};
        if (check.pass_font_path) {
            run_command.push_back(root + "/share/fonts/selawk.ttf");
        }
        ProcessResult program_result;
        run_error.clear();
        const bool run_launched = RunProcess(
            run_command, temp_dir.path, 60000, is_cancelled, program_result,
            run_error);
        if (check_cancelled()) {
            out_error = "Sanity check cancelled.";
            return false;
        }
        const std::string program_output = CombinedOutput(program_result);
        if (!run_launched) {
            detail = "cannot start compiled program: " + run_error;
            record_result(name, false, detail);
            continue;
        }
        if (program_result.timed_out) {
            detail = "program timed out";
            record_result(name, false, detail);
            continue;
        }
        if (program_result.exit_code != 0) {
            detail = "program exited " +
                     std::to_string(program_result.exit_code) + ": " +
                     program_output;
            record_result(name, false, detail);
            continue;
        }
        if (program_output.find(check.marker) == std::string::npos) {
            detail = std::string("missing marker '") + check.marker +
                     "' in output: " + program_output;
            record_result(name, false, detail);
            continue;
        }
        record_result(name, true, "");
    }

    if (failure_count != 0) {
        out_error = first_failure;
        return false;
    }
    if (on_progress) on_progress(100, "Sanity check passed.");
    return true;
}

}  // namespace nirqo::installer
