// runtime/src/fatal_linux.cpp
// Linux/POSIX implementation of nrq_runtime_fatal, nrq_panic and
// nrq_assert_failed.
//
// Implementation notes:
//   - Writes directly to file descriptor 2 for the same reason io_linux.cpp
//     writes descriptors 1 and 2: the runtime boundary stays independent of the
//     C stdio layer.
//   - Exit code 70 (EX_SOFTWARE on POSIX) is shared with the Windows runtime so
//     test suites that assert on the termination code behave identically.
//   - The message is written to stderr before _exit so the caller's diagnostic
//     appears even if stdout is closed.

#include "nirqoba/runtime/fatal.h"

#include <cerrno>
#include <cstring>
#include <unistd.h>

using namespace std;

namespace {

void write_standard_error(const char* text, size_t length) {
    if (text == nullptr || length == 0) return;
    size_t written = 0;
    while (written < length) {
        const ssize_t chunk = ::write(2, text + written, length - written);
        if (chunk > 0) {
            written += static_cast<size_t>(chunk);
            continue;
        }
        if (chunk < 0 && errno == EINTR) continue;
        break;
    }
}

void write_standard_error_cstr(const char* text) {
    if (text == nullptr) return;
    write_standard_error(text, std::strlen(text));
}

// `prefix` + `message` + newline. The prefix is written even when the message is
// empty, so `panic("")` and `assert(false)` name themselves in the log.
[[noreturn]] void write_prefixed_and_exit(const char* prefix,
                                          const char* message) {
    write_standard_error_cstr(prefix);
    if (message != nullptr && message[0] != '\0') {
        write_standard_error_cstr(message);
    }
    write_standard_error_cstr("\n");
    ::_exit(70);
}

}  // namespace

extern "C" {

[[noreturn]] void nrq_panic(const char* message) {
    write_prefixed_and_exit("panic: ", message);
}

[[noreturn]] void nrq_assert_failed(const char* message) {
    if (message != nullptr && message[0] != '\0') {
        write_prefixed_and_exit("assertion failed: ", message);
    }
    write_prefixed_and_exit("assertion failed", nullptr);
}

[[noreturn]] void nrq_runtime_fatal(const char* message) {
    if (message != nullptr) {
        write_standard_error_cstr(message);
        write_standard_error_cstr("\n");
    }
    ::_exit(70);
}

}  // extern "C"
