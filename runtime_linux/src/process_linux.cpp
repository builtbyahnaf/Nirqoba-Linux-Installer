// runtime/src/process_linux.cpp
// Linux/POSIX process execution runtime behind `lib/std/process.nrqoba`.
//
// Processes launch through fork + execve with an explicit argv vector, so no
// shell ever interprets arguments. Pipes are used for captured streams and are
// drained by dedicated reader threads to prevent full-pipe deadlocks. The
// executable is resolved against PATH in the parent before fork so the child
// only performs async-signal-safe calls between fork and exec.

#include "nirqoba/runtime/process.h"

#include "posix_errno_win32.h"
#include "win32_errors_linux.h"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <poll.h>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

extern char** environ;

namespace {

int32_t status_from(int error) {
    return error != 0 ? error : ERROR_GEN_FAILURE;
}

bool valid_utf8(const char* text) {
    if (text == nullptr) return false;
    const auto* bytes = reinterpret_cast<const unsigned char*>(text);
    size_t index = 0;
    while (bytes[index] != 0) {
        const unsigned char lead = bytes[index];
        size_t length = 0;
        if (lead < 0x80) {
            length = 1;
        } else if ((lead & 0xE0) == 0xC0) {
            length = 2;
            if (lead < 0xC2) return false;
        } else if ((lead & 0xF0) == 0xE0) {
            length = 3;
        } else if ((lead & 0xF8) == 0xF0) {
            length = 4;
            if (lead > 0xF4) return false;
        } else {
            return false;
        }
        for (size_t i = 1; i < length; ++i) {
            if ((bytes[index + i] & 0xC0) != 0x80) return false;
        }
        if (length == 3) {
            const unsigned cp = ((lead & 0x0Fu) << 12) |
                                ((bytes[index + 1] & 0x3Fu) << 6) |
                                (bytes[index + 2] & 0x3Fu);
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        } else if (length == 4) {
            const unsigned cp = ((lead & 0x07u) << 18) |
                                ((bytes[index + 1] & 0x3Fu) << 12) |
                                ((bytes[index + 2] & 0x3Fu) << 6) |
                                (bytes[index + 3] & 0x3Fu);
            if (cp < 0x10000 || cp > 0x10FFFF) return false;
        }
        index += length;
    }
    return true;
}

bool valid_env_name(const std::string& name) {
    if (name.empty()) return false;
    return name.find('=') == std::string::npos;
}

struct EnvOp {
    std::string name;
    std::string value;
    bool remove = false;
};

struct Command {
    std::string program;
    std::vector<std::string> args;
    bool has_working_dir = false;
    std::string working_dir;
    bool inherit_env = true;
    std::vector<EnvOp> env_ops;
    int32_t stdio[3] = {0, 0, 0};
};

struct Process {
    pid_t pid = -1;
    int stdin_fd = -1;
    int stdout_fd = -1;
    int stderr_fd = -1;
    std::thread stdout_thread;
    std::thread stderr_thread;
    bool stdout_thread_started = false;
    bool stderr_thread_started = false;
    std::mutex state_mutex;
    std::mutex output_mutex;
    std::string stdout_buffer;
    std::string stderr_buffer;
    bool exited = false;
    int64_t exit_code = 0;
    bool abnormal = false;
    bool terminated = false;
};

void close_fd(int& fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

int32_t build_environment(const Command& command,
                          std::vector<std::string>& entries) {
    std::map<std::string, std::string> environment;
    if (command.inherit_env && environ != nullptr) {
        for (char** entry = environ; *entry != nullptr; ++entry) {
            const char* text = *entry;
            if (text == nullptr || text[0] == '\0') continue;
            const char* separator = std::strchr(text, '=');
            if (separator == nullptr || separator == text) continue;
            environment[std::string(text, separator - text)] =
                std::string(separator + 1);
        }
    }
    for (const EnvOp& op : command.env_ops) {
        if (op.remove) {
            environment.erase(op.name);
        } else {
            environment[op.name] = op.value;
        }
    }
    entries.clear();
    entries.reserve(environment.size());
    for (const auto& pair : environment) {
        entries.push_back(pair.first + "=" + pair.second);
    }
    return 0;
}

std::string environment_path(const std::vector<std::string>& entries) {
    for (const std::string& entry : entries) {
        if (entry.compare(0, 5, "PATH=") == 0) return entry.substr(5);
    }
    const char* inherited = std::getenv("PATH");
    if (inherited != nullptr && inherited[0] != '\0') return inherited;
    return "/usr/local/bin:/usr/bin:/bin";
}

// Resolves `program` the way CreateProcessW searches for the executable:
// names containing a slash are used as-is; bare names are searched against
// PATH (and, as Windows does, the current directory first).
int32_t resolve_program(const std::string& program,
                        const std::vector<std::string>& env_entries,
                        std::string& resolved) {
    if (program.find('/') != std::string::npos) {
        resolved = program;
        return 0;
    }
    std::vector<std::string> directories;
    directories.push_back(".");
    const std::string path = environment_path(env_entries);
    size_t start = 0;
    while (start <= path.size()) {
        const size_t end = path.find(':', start);
        std::string directory =
            end == std::string::npos ? path.substr(start)
                                     : path.substr(start, end - start);
        if (directory.empty()) directory = ".";
        directories.push_back(std::move(directory));
        if (end == std::string::npos) break;
        start = end + 1;
    }
    int32_t fallback_error = ERROR_FILE_NOT_FOUND;
    for (const std::string& directory : directories) {
        const std::string candidate =
            directory == "." ? program : (directory + "/" + program);
        struct stat info {};
        if (::stat(candidate.c_str(), &info) != 0) continue;
        if (!S_ISREG(info.st_mode)) continue;
        if (::access(candidate.c_str(), X_OK) != 0) {
            fallback_error = nirq::posix::win32_from_last_errno();
            continue;
        }
        resolved = candidate;
        return 0;
    }
    return fallback_error;
}

struct StreamSetup {
    int child_fd = -1;   // descriptor the child inherits as stdio
    int parent_fd = -1;  // descriptor kept by the parent (pipe end), -1 if none
    bool child_owned = false;
};

int open_dev_null(bool input) {
    return ::open("/dev/null", (input ? O_RDONLY : O_WRONLY) | O_CLOEXEC);
}

int32_t setup_stream(int32_t mode, bool is_stdin, int which,
                     StreamSetup& out) {
    out = StreamSetup();
    if (mode == 1) {
        int fds[2] = {-1, -1};
        if (::pipe2(fds, O_CLOEXEC) != 0) {
            return nirq::posix::win32_from_last_errno();
        }
        if (is_stdin) {
            out.child_fd = fds[0];
            out.parent_fd = fds[1];
        } else {
            out.child_fd = fds[1];
            out.parent_fd = fds[0];
        }
        out.child_owned = true;
        return 0;
    }
    if (mode == 2) {
        out.child_fd = open_dev_null(is_stdin);
        if (out.child_fd < 0) {
            return nirq::posix::win32_from_last_errno();
        }
        out.child_owned = true;
        return 0;
    }
    // Inherit the parent's corresponding standard stream.
    out.child_fd = which;
    out.parent_fd = -1;
    out.child_owned = false;
    return 0;
}

void cleanup_stream(StreamSetup& stream) {
    if (stream.child_owned) close_fd(stream.child_fd);
    close_fd(stream.parent_fd);
}

void reader_loop(int fd, Process* process, bool is_stderr) {
    if (fd < 0) return;
    char buffer[8192];
    for (;;) {
        const ssize_t got = ::read(fd, buffer, sizeof(buffer));
        if (got > 0) {
            std::lock_guard<std::mutex> lock(process->output_mutex);
            if (is_stderr) {
                process->stderr_buffer.append(buffer, static_cast<size_t>(got));
            } else {
                process->stdout_buffer.append(buffer, static_cast<size_t>(got));
            }
            continue;
        }
        if (got < 0 && errno == EINTR) continue;
        break;
    }
}

int32_t update_status_locked(Process* process, bool block, bool* running) {
    *running = false;
    if (process->exited) return 0;
    if (process->pid <= 0) {
        process->exited = true;
        return 0;
    }
    int status = 0;
    for (;;) {
        const pid_t got = ::waitpid(process->pid, &status, block ? 0 : WNOHANG);
        if (got == 0) {
            *running = true;
            return 0;
        }
        if (got < 0) {
            if (errno == EINTR) continue;
            if (errno == ECHILD) {
                process->exited = true;
                process->pid = -1;
                return 0;
            }
            return status_from(nirq::posix::win32_from_last_errno());
        }
        break;
    }
    if (WIFEXITED(status)) {
        process->exit_code = WEXITSTATUS(status);
        process->abnormal = false;
    } else if (WIFSIGNALED(status)) {
        if (process->terminated) {
            process->exit_code = 1;
            process->abnormal = false;
        } else {
            process->exit_code = 128 + WTERMSIG(status);
            process->abnormal = true;
        }
    } else {
        process->exit_code = 0;
        process->abnormal = false;
    }
    process->pid = -1;
    close_fd(process->stdin_fd);
    if (process->stdout_thread_started) {
        process->stdout_thread.join();
        process->stdout_thread_started = false;
    }
    if (process->stderr_thread_started) {
        process->stderr_thread.join();
        process->stderr_thread_started = false;
    }
    close_fd(process->stdout_fd);
    close_fd(process->stderr_fd);
    process->exited = true;
    return 0;
}

// Writes all bytes to `fd` while suppressing SIGPIPE for this thread, so a
// closed child stdin reports ERROR_BROKEN_PIPE instead of killing the parent.
bool write_all_no_sigpipe(int fd, const void* data, size_t len,
                          int32_t& error) {
    sigset_t blocked;
    sigset_t previous;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGPIPE);
    const bool masked =
        ::pthread_sigmask(SIG_BLOCK, &blocked, &previous) == 0;
    const auto* bytes = static_cast<const uint8_t*>(data);
    size_t total = 0;
    bool ok = true;
    error = 0;
    while (total < len) {
        const ssize_t written = ::write(fd, bytes + total, len - total);
        if (written > 0) {
            total += static_cast<size_t>(written);
            continue;
        }
        if (written < 0 && errno == EINTR) continue;
        if (written == 0) {
            error = ERROR_WRITE_FAULT;
        } else if (errno == EPIPE) {
            error = ERROR_BROKEN_PIPE;
        } else {
            error = nirq::posix::win32_from_last_errno();
        }
        ok = false;
        break;
    }
    if (masked) {
        if (!ok && error == ERROR_BROKEN_PIPE) {
            // Consume the SIGPIPE raised by the failed write before unblocking.
            struct timespec zero {};
            zero.tv_sec = 0;
            zero.tv_nsec = 0;
            while (::sigtimedwait(&blocked, nullptr, &zero) > 0) {
            }
        }
        ::pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    }
    return ok;
}

int32_t copy_buffer_to_malloc(const std::string& source, bool null_terminate,
                              void** out_data, int64_t* out_len) {
    if (null_terminate) {
        const size_t bytes = source.size() + 1;
        char* copy = static_cast<char*>(std::malloc(bytes));
        if (copy == nullptr) return ERROR_NOT_ENOUGH_MEMORY;
        if (!source.empty()) std::memcpy(copy, source.data(), source.size());
        copy[source.size()] = '\0';
        *out_data = copy;
        return 0;
    }
    *out_data = nullptr;
    if (out_len != nullptr) *out_len = 0;
    if (source.empty()) return 0;
    void* copy = std::malloc(source.size());
    if (copy == nullptr) return ERROR_NOT_ENOUGH_MEMORY;
    std::memcpy(copy, source.data(), source.size());
    *out_data = copy;
    if (out_len != nullptr) *out_len = static_cast<int64_t>(source.size());
    return 0;
}

int32_t copy_process_output(void* handle, bool is_stderr,
                            void** out_data, int64_t* out_len) {
    if (handle == nullptr || out_data == nullptr || out_len == nullptr) {
        return ERROR_INVALID_PARAMETER;
    }
    auto* process = static_cast<Process*>(handle);
    std::lock_guard<std::mutex> lock(process->output_mutex);
    return copy_buffer_to_malloc(
        is_stderr ? process->stderr_buffer : process->stdout_buffer, false,
        out_data, out_len);
}

int32_t copy_process_output_text(void* handle, bool is_stderr,
                                 void** out_str) {
    if (handle == nullptr || out_str == nullptr) {
        return ERROR_INVALID_PARAMETER;
    }
    auto* process = static_cast<Process*>(handle);
    std::lock_guard<std::mutex> lock(process->output_mutex);
    return copy_buffer_to_malloc(
        is_stderr ? process->stderr_buffer : process->stdout_buffer, true,
        out_str, nullptr);
}

}  // namespace

extern "C" {

int32_t nrq_process_command_create(const char* program, void** out_command) {
    if (out_command == nullptr) return ERROR_INVALID_PARAMETER;
    *out_command = nullptr;
    if (program == nullptr || program[0] == '\0') {
        return ERROR_INVALID_PARAMETER;
    }
    if (!valid_utf8(program)) return ERROR_INVALID_PARAMETER;
    try {
        auto* command = new Command();
        command->program = program;
        *out_command = command;
    } catch (...) {
        return ERROR_NOT_ENOUGH_MEMORY;
    }
    return 0;
}

int32_t nrq_process_command_add_arg(void* handle, const char* arg) {
    if (handle == nullptr || arg == nullptr) return ERROR_INVALID_PARAMETER;
    if (!valid_utf8(arg)) return ERROR_INVALID_PARAMETER;
    auto* command = static_cast<Command*>(handle);
    try {
        command->args.push_back(arg);
    } catch (...) {
        return ERROR_NOT_ENOUGH_MEMORY;
    }
    return 0;
}

int32_t nrq_process_command_set_working_directory(void* handle,
                                                  const char* directory) {
    if (handle == nullptr) return ERROR_INVALID_PARAMETER;
    auto* command = static_cast<Command*>(handle);
    if (directory == nullptr || directory[0] == '\0') {
        command->has_working_dir = false;
        command->working_dir.clear();
        return 0;
    }
    if (!valid_utf8(directory)) return ERROR_INVALID_PARAMETER;
    try {
        command->working_dir = directory;
        command->has_working_dir = true;
    } catch (...) {
        return ERROR_NOT_ENOUGH_MEMORY;
    }
    return 0;
}

void nrq_process_command_set_inherit_environment(void* handle,
                                                 int32_t inherit) {
    if (handle == nullptr) return;
    static_cast<Command*>(handle)->inherit_env = inherit != 0;
}

int32_t nrq_process_command_set_env(void* handle, const char* name,
                                    const char* value) {
    if (handle == nullptr || name == nullptr || value == nullptr) {
        return ERROR_INVALID_PARAMETER;
    }
    if (!valid_utf8(name)) return ERROR_INVALID_PARAMETER;
    auto* command = static_cast<Command*>(handle);
    try {
        std::string env_name = name;
        if (!valid_env_name(env_name)) return ERROR_INVALID_PARAMETER;
        EnvOp op;
        op.name = std::move(env_name);
        op.value = valid_utf8(value) ? value : "";
        op.remove = false;
        command->env_ops.push_back(std::move(op));
    } catch (...) {
        return ERROR_NOT_ENOUGH_MEMORY;
    }
    return 0;
}

int32_t nrq_process_command_remove_env(void* handle, const char* name) {
    if (handle == nullptr || name == nullptr) {
        return ERROR_INVALID_PARAMETER;
    }
    if (!valid_utf8(name)) return ERROR_INVALID_PARAMETER;
    auto* command = static_cast<Command*>(handle);
    try {
        std::string env_name = name;
        if (!valid_env_name(env_name)) return ERROR_INVALID_PARAMETER;
        EnvOp op;
        op.name = std::move(env_name);
        op.remove = true;
        command->env_ops.push_back(std::move(op));
    } catch (...) {
        return ERROR_NOT_ENOUGH_MEMORY;
    }
    return 0;
}

int32_t nrq_process_command_set_stdio(void* handle, int32_t stream,
                                      int32_t mode) {
    if (handle == nullptr) return ERROR_INVALID_PARAMETER;
    if (stream < 0 || stream > 2 || mode < 0 || mode > 2) {
        return ERROR_INVALID_PARAMETER;
    }
    static_cast<Command*>(handle)->stdio[stream] = mode;
    return 0;
}

void nrq_process_command_free(void* handle) {
    delete static_cast<Command*>(handle);
}

int32_t nrq_process_spawn(void* handle, void** out_process) {
    if (out_process == nullptr) return ERROR_INVALID_PARAMETER;
    *out_process = nullptr;
    if (handle == nullptr) return ERROR_INVALID_PARAMETER;
    const auto* command = static_cast<const Command*>(handle);

    std::vector<std::string> env_entries;
    std::vector<std::string> argv_storage;
    std::vector<char*> argv;
    std::vector<char*> envp;
    std::string resolved_program;
    std::string working_dir;

    try {
        build_environment(*command, env_entries);
        const int32_t resolve_status =
            resolve_program(command->program, env_entries, resolved_program);
        if (resolve_status != 0) return resolve_status;
        argv_storage.reserve(command->args.size() + 1);
        argv_storage.push_back(command->program);
        for (const std::string& arg : command->args) argv_storage.push_back(arg);
        argv.reserve(argv_storage.size() + 1);
        for (std::string& item : argv_storage) argv.push_back(item.data());
        argv.push_back(nullptr);
        envp.reserve(env_entries.size() + 1);
        for (std::string& item : env_entries) envp.push_back(item.data());
        envp.push_back(nullptr);
        if (command->has_working_dir) working_dir = command->working_dir;
    } catch (...) {
        return ERROR_NOT_ENOUGH_MEMORY;
    }

    StreamSetup stdin_setup, stdout_setup, stderr_setup;
    int32_t stream_error =
        setup_stream(command->stdio[0], true, 0, stdin_setup);
    if (stream_error == 0) {
        stream_error = setup_stream(command->stdio[1], false, 1, stdout_setup);
    }
    if (stream_error == 0) {
        stream_error = setup_stream(command->stdio[2], false, 2, stderr_setup);
    }
    if (stream_error != 0) {
        cleanup_stream(stdin_setup);
        cleanup_stream(stdout_setup);
        cleanup_stream(stderr_setup);
        return stream_error;
    }

    // Mode 0 inherits the parent's descriptor; replace an unusable standard
    // stream with /dev/null so the child always starts with valid fds 0..2.
    for (int which = 0; which < 3; ++which) {
        StreamSetup& setup = which == 0 ? stdin_setup
                                        : (which == 1 ? stdout_setup
                                                      : stderr_setup);
        if (!setup.child_owned) {
            if (::fcntl(setup.child_fd, F_GETFD) == -1) {
                const int replacement = open_dev_null(which == 0);
                if (replacement < 0) {
                    stream_error = nirq::posix::win32_from_last_errno();
                    cleanup_stream(stdin_setup);
                    cleanup_stream(stdout_setup);
                    cleanup_stream(stderr_setup);
                    return stream_error;
                }
                setup.child_fd = replacement;
                setup.child_owned = true;
            }
        }
    }

    int error_pipe[2] = {-1, -1};
    if (::pipe2(error_pipe, O_CLOEXEC) != 0) {
        stream_error = nirq::posix::win32_from_last_errno();
        cleanup_stream(stdin_setup);
        cleanup_stream(stdout_setup);
        cleanup_stream(stderr_setup);
        return stream_error;
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        stream_error = nirq::posix::win32_from_last_errno();
        ::close(error_pipe[0]);
        ::close(error_pipe[1]);
        cleanup_stream(stdin_setup);
        cleanup_stream(stdout_setup);
        cleanup_stream(stderr_setup);
        return stream_error;
    }

    if (pid == 0) {
        // Child: async-signal-safe calls only.
        ::close(error_pipe[0]);
        // Close the parent's ends of the pipes.
        if (stdin_setup.parent_fd >= 0) ::close(stdin_setup.parent_fd);
        if (stdout_setup.parent_fd >= 0) ::close(stdout_setup.parent_fd);
        if (stderr_setup.parent_fd >= 0) ::close(stderr_setup.parent_fd);
        if (!working_dir.empty() && ::chdir(working_dir.c_str()) != 0) {
            const int error = errno;
            (void)::write(error_pipe[1], &error, sizeof(error));
            ::_exit(127);
        }
        const int child_fds[3] = {stdin_setup.child_fd, stdout_setup.child_fd,
                                  stderr_setup.child_fd};
        for (int which = 0; which < 3; ++which) {
            if (child_fds[which] != which) {
                if (::dup2(child_fds[which], which) < 0) {
                    const int error = errno;
                    (void)::write(error_pipe[1], &error, sizeof(error));
                    ::_exit(127);
                }
            }
        }
        for (int which = 0; which < 3; ++which) {
            if (child_fds[which] > 2) ::close(child_fds[which]);
        }
        ::execve(resolved_program.c_str(), argv.data(), envp.data());
        const int error = errno;
        (void)::write(error_pipe[1], &error, sizeof(error));
        ::_exit(127);
    }

    // Parent: close the child's ends and wait for exec to succeed or report.
    ::close(error_pipe[1]);
    if (stdin_setup.child_owned) close_fd(stdin_setup.child_fd);
    if (stdout_setup.child_owned) close_fd(stdout_setup.child_fd);
    if (stderr_setup.child_owned) close_fd(stderr_setup.child_fd);

    int32_t exec_error = 0;
    int child_errno = 0;
    size_t got = 0;
    while (got < sizeof(child_errno)) {
        const ssize_t n = ::read(error_pipe[0],
                                 reinterpret_cast<char*>(&child_errno) + got,
                                 sizeof(child_errno) - got);
        if (n > 0) {
            got += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    ::close(error_pipe[0]);
    if (got == sizeof(child_errno)) {
        while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
        }
        exec_error = nirq::posix::win32_from_errno(child_errno);
        close_fd(stdin_setup.parent_fd);
        close_fd(stdout_setup.parent_fd);
        close_fd(stderr_setup.parent_fd);
        return status_from(exec_error);
    }
    // A partial write is not produced by a single atomic write of an int.
    if (got != 0) {
        while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
        }
        close_fd(stdin_setup.parent_fd);
        close_fd(stdout_setup.parent_fd);
        close_fd(stderr_setup.parent_fd);
        return ERROR_GEN_FAILURE;
    }

    auto* process = new (std::nothrow) Process();
    if (process == nullptr) {
        ::kill(pid, SIGKILL);
        while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
        }
        close_fd(stdin_setup.parent_fd);
        close_fd(stdout_setup.parent_fd);
        close_fd(stderr_setup.parent_fd);
        return ERROR_NOT_ENOUGH_MEMORY;
    }
    process->pid = pid;
    process->stdin_fd = stdin_setup.parent_fd;
    process->stdout_fd = stdout_setup.parent_fd;
    process->stderr_fd = stderr_setup.parent_fd;

    try {
        if (process->stdout_fd >= 0) {
            process->stdout_thread = std::thread(
                reader_loop, process->stdout_fd, process, false);
            process->stdout_thread_started = true;
        }
        if (process->stderr_fd >= 0) {
            process->stderr_thread = std::thread(
                reader_loop, process->stderr_fd, process, true);
            process->stderr_thread_started = true;
        }
    } catch (...) {
        ::kill(process->pid, SIGKILL);
        bool running = false;
        update_status_locked(process, true, &running);
        nrq_process_free(process);
        return ERROR_NOT_ENOUGH_MEMORY;
    }

    *out_process = process;
    return 0;
}

int32_t nrq_process_wait(void* handle) {
    if (handle == nullptr) return ERROR_INVALID_PARAMETER;
    auto* process = static_cast<Process*>(handle);
    std::lock_guard<std::mutex> lock(process->state_mutex);
    bool running = false;
    return update_status_locked(process, true, &running);
}

int32_t nrq_process_status(void* handle, int32_t* out_running,
                           int64_t* out_code, int32_t* out_abnormal) {
    if (out_running != nullptr) *out_running = 0;
    if (out_code != nullptr) *out_code = 0;
    if (out_abnormal != nullptr) *out_abnormal = 0;
    if (handle == nullptr) return ERROR_INVALID_PARAMETER;
    auto* process = static_cast<Process*>(handle);
    std::lock_guard<std::mutex> lock(process->state_mutex);
    bool running = false;
    const int32_t status = update_status_locked(process, false, &running);
    if (status != 0) return status;
    if (out_running != nullptr) *out_running = running ? 1 : 0;
    if (!running && process->exited) {
        if (out_code != nullptr) *out_code = process->exit_code;
        if (out_abnormal != nullptr) *out_abnormal = process->abnormal ? 1 : 0;
    }
    return 0;
}

int32_t nrq_process_is_running(void* handle) {
    int32_t running = 0;
    if (nrq_process_status(handle, &running, nullptr, nullptr) != 0) return 0;
    return running != 0 ? 1 : 0;
}

int32_t nrq_process_terminate(void* handle, int32_t* out_requested) {
    if (out_requested != nullptr) *out_requested = 0;
    if (handle == nullptr) return ERROR_INVALID_PARAMETER;
    auto* process = static_cast<Process*>(handle);
    std::lock_guard<std::mutex> lock(process->state_mutex);
    if (process->exited || process->pid <= 0) return 0;
    bool running = false;
    const int32_t status = update_status_locked(process, false, &running);
    if (status != 0) return status;
    if (!running) return 0;
    process->terminated = true;
    if (::kill(process->pid, SIGKILL) != 0 && errno != ESRCH) {
        return status_from(nirq::posix::win32_from_last_errno());
    }
    if (out_requested != nullptr) *out_requested = 1;
    return 0;
}

int32_t nrq_process_write_stdin(void* handle, const void* data, int64_t len) {
    if (handle == nullptr || len < 0 || (len > 0 && data == nullptr)) {
        return ERROR_INVALID_PARAMETER;
    }
    auto* process = static_cast<Process*>(handle);
    std::lock_guard<std::mutex> lock(process->state_mutex);
    if (process->stdin_fd < 0) return ERROR_INVALID_HANDLE;
    int32_t error = 0;
    if (!write_all_no_sigpipe(process->stdin_fd, data,
                              static_cast<size_t>(len), error)) {
        return error;
    }
    return 0;
}

int32_t nrq_process_close_stdin(void* handle) {
    if (handle == nullptr) return ERROR_INVALID_PARAMETER;
    auto* process = static_cast<Process*>(handle);
    std::lock_guard<std::mutex> lock(process->state_mutex);
    if (process->stdin_fd < 0) return 0;
    if (::close(process->stdin_fd) != 0) {
        const int32_t error = status_from(nirq::posix::win32_from_last_errno());
        process->stdin_fd = -1;
        return error;
    }
    process->stdin_fd = -1;
    return 0;
}

int32_t nrq_process_stdout_bytes(void* handle, void** out_data,
                                 int64_t* out_len) {
    return copy_process_output(handle, false, out_data, out_len);
}

int32_t nrq_process_stderr_bytes(void* handle, void** out_data,
                                 int64_t* out_len) {
    return copy_process_output(handle, true, out_data, out_len);
}

int32_t nrq_process_stdout_text(void* handle, void** out_str) {
    return copy_process_output_text(handle, false, out_str);
}

int32_t nrq_process_stderr_text(void* handle, void** out_str) {
    return copy_process_output_text(handle, true, out_str);
}

uint8_t nrq_process_byte_at(const void* data, int64_t index) {
    if (data == nullptr || index < 0) return 0;
    return static_cast<const uint8_t*>(data)[static_cast<size_t>(index)];
}

const char* nrq_process_cstr_view(const void* buf) {
    return buf != nullptr ? static_cast<const char*>(buf) : "";
}

void nrq_process_free_bytes(void* data) {
    if (data != nullptr) std::free(data);
}

int32_t nrq_process_close(void* handle) {
    if (handle == nullptr) return ERROR_INVALID_PARAMETER;
    auto* process = static_cast<Process*>(handle);
    std::lock_guard<std::mutex> lock(process->state_mutex);
    int32_t result = 0;
    if (!process->exited) {
        bool running = false;
        result = update_status_locked(process, false, &running);
        if (result == 0 && running && process->pid > 0) {
            process->terminated = true;
            if (::kill(process->pid, SIGKILL) != 0 && errno != ESRCH) {
                result = status_from(nirq::posix::win32_from_last_errno());
            } else {
                result = update_status_locked(process, true, &running);
            }
        }
    }
    return result;
}

void nrq_process_free(void* handle) {
    if (handle == nullptr) return;
    auto* process = static_cast<Process*>(handle);
    nrq_process_close(process);
    delete process;
}

int32_t nrq_process_current_executable(void** out_path) {
    if (out_path == nullptr) return ERROR_INVALID_PARAMETER;
    *out_path = nullptr;
    size_t size = 256;
    std::string buffer;
    for (;;) {
        try {
            buffer.resize(size);
        } catch (...) {
            return ERROR_NOT_ENOUGH_MEMORY;
        }
        const ssize_t length =
            ::readlink("/proc/self/exe", buffer.data(), buffer.size());
        if (length < 0) {
            return status_from(nirq::posix::win32_from_last_errno());
        }
        if (static_cast<size_t>(length) < buffer.size()) {
            buffer.resize(static_cast<size_t>(length));
            break;
        }
        if (size >= 1u << 20) return ERROR_INSUFFICIENT_BUFFER;
        size *= 2;
    }
    char* copy = nirq::posix::duplicate_cstr(buffer.data(), buffer.size());
    if (copy == nullptr) return ERROR_NOT_ENOUGH_MEMORY;
    *out_path = copy;
    return 0;
}

int32_t nrq_process_error_message(int32_t code, void** out_str) {
    if (out_str == nullptr) return ERROR_INVALID_PARAMETER;
    *out_str = nullptr;
    const std::string text = nirq::posix::win32_error_text(code);
    char* copy = nirq::posix::duplicate_cstr(text.data(), text.size());
    if (copy == nullptr) return ERROR_NOT_ENOUGH_MEMORY;
    *out_str = copy;
    return 0;
}

}  // extern "C"
