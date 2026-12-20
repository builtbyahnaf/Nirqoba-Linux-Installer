// runtime/src/io_linux.cpp
// Linux/POSIX implementation of nrq_print_*, nrq_runtime_init and
// nrq_runtime_shutdown.
//
// The Windows runtime writes through WriteFile to keep stdout independent of
// the C stdio layer. Linux does the same with write() on descriptors 1 and 2.

#include "nirqoba/runtime/io.h"
#include "nirqoba/runtime/fatal.h"
#include "nirqoba/runtime/file.h"

#include "runtime_buffers.h"
#include "runtime_shutdown.h"
#include "win32_errors_linux.h"
#include "posix_errno_win32.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <unistd.h>

namespace {

bool descriptor_valid(int fd) {
    return ::fcntl(fd, F_GETFD) != -1;
}

// Writes every byte of `data`, returning 0 or a Win32 error code.
int32_t write_all(int fd, const char* data, size_t size) {
    size_t written = 0;
    while (written < size) {
        const ssize_t chunk = ::write(fd, data + written, size - written);
        if (chunk > 0) {
            written += static_cast<size_t>(chunk);
            continue;
        }
        if (chunk < 0 && errno == EINTR) continue;
        if (chunk == 0) return ERROR_WRITE_FAULT;
        return nirq::posix::win32_from_errno(errno);
    }
    return 0;
}

// Complete-write helper for the standard-stream API. Keeps writing until every
// byte has reached the descriptor. Each stream has its own mutex so one call's
// bytes are contiguous; stdout and stderr do not block each other.
int32_t write_standard_stream(int fd, std::mutex& stream_mutex,
                              const char* data, int64_t len) {
    if (len < 0) return ERROR_INVALID_PARAMETER;
    if (len == 0) return 0;
    if (data == nullptr) return ERROR_INVALID_PARAMETER;
    std::lock_guard<std::mutex> guard(stream_mutex);
    if (fd < 0 || !descriptor_valid(fd)) return ERROR_INVALID_HANDLE;
    int64_t total = 0;
    while (total < len) {
        const uint64_t remaining = static_cast<uint64_t>(len - total);
        const size_t chunk = static_cast<size_t>(
            remaining > 0x7fffffffu ? 0x7fffffffu : remaining);
        const int32_t status = write_all(fd, data + total, chunk);
        if (status != 0) return status;
        total += static_cast<int64_t>(chunk);
    }
    return 0;
}

}  // namespace

extern "C" {

int32_t nrq_io_write_stdout(const char* data, int64_t len) {
    static std::mutex stdout_mutex;
    return write_standard_stream(1, stdout_mutex, data, len);
}

int32_t nrq_io_write_stderr(const char* data, int64_t len) {
    static std::mutex stderr_mutex;
    return write_standard_stream(2, stderr_mutex, data, len);
}

int32_t nrq_print_string(const char* utf8, size_t byte_len) {
    if (!descriptor_valid(1)) return 0;
    if (byte_len > 0) {
        const int32_t err = write_all(1, utf8, byte_len);
        if (err != 0) return err;
    }
    const char newline = '\n';
    return write_all(1, &newline, 1);
}

int32_t nrq_print_cstr(const char* utf8) {
    if (utf8 == nullptr) return nrq_print_string("", 0);
    size_t len = 0;
    while (utf8[len] != '\0') ++len;
    return nrq_print_string(utf8, len);
}

int32_t nrq_print_int(int64_t val) {
    if (!descriptor_valid(1)) return 0;
    char buf[32];
    int len = 0;
    uint64_t uval;
    if (val < 0) {
        buf[len++] = '-';
        uval = static_cast<uint64_t>(-(val + 1)) + 1;
    } else {
        uval = static_cast<uint64_t>(val);
    }
    char digits[24];
    int dcount = 0;
    do {
        digits[dcount++] = static_cast<char>('0' + (uval % 10));
        uval /= 10;
    } while (uval > 0);
    while (dcount > 0) buf[len++] = digits[--dcount];
    buf[len++] = '\n';
    return write_all(1, buf, static_cast<size_t>(len));
}

// A pointer prints as its address and is never dereferenced. A null pointer
// prints as NULL so absence is distinguishable from a legitimate address.
int32_t nrq_print_pointer(const void* value) {
    if (value == nullptr) return nrq_print_string("NULL", 4);
    return nrq_print_uint(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(value)));
}

int32_t nrq_print_uint(uint64_t val) {
    if (!descriptor_valid(1)) return 0;
    char buf[32];
    int len = 0;
    char digits[24];
    int dcount = 0;
    do {
        digits[dcount++] = static_cast<char>('0' + (val % 10));
        val /= 10;
    } while (val > 0);
    while (dcount > 0) buf[len++] = digits[--dcount];
    buf[len++] = '\n';
    return write_all(1, buf, static_cast<size_t>(len));
}

int32_t nrq_print_f64(double val) {
    if (!descriptor_valid(1)) return 0;
    char buf[64];
    int n = std::snprintf(buf, sizeof(buf) - 2, "%.15g", val);
    if (n < 0) n = 0;
    buf[n++] = '\n';
    return write_all(1, buf, static_cast<size_t>(n));
}

int32_t nrq_print_f32(float val) {
    return nrq_print_f64(static_cast<double>(val));
}

int32_t nrq_print_bool(int32_t val) {
    if (!descriptor_valid(1)) return 0;
    if (val != 0) return write_all(1, "true\n", 5);
    return write_all(1, "false\n", 6);
}

int32_t nrq_print_char(uint32_t cp) {
    if (!descriptor_valid(1)) return 0;
    char buf[8];
    int len = 0;
    if (cp <= 0x7F) {
        buf[len++] = static_cast<char>(cp);
    } else if (cp <= 0x7FF) {
        buf[len++] = static_cast<char>(0xC0 | ((cp >> 6) & 0x1F));
        buf[len++] = static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp <= 0xFFFF) {
        buf[len++] = static_cast<char>(0xE0 | ((cp >> 12) & 0x0F));
        buf[len++] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        buf[len++] = static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp <= 0x10FFFF) {
        buf[len++] = static_cast<char>(0xF0 | ((cp >> 18) & 0x07));
        buf[len++] = static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        buf[len++] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        buf[len++] = static_cast<char>(0x80 | (cp & 0x3F));
    }
    buf[len++] = '\n';
    return write_all(1, buf, static_cast<size_t>(len));
}

void nrq_runtime_init(void) {}

void nrq_runtime_shutdown(void) {
    // `system.exit` reaches shutdown from an arbitrary language call site, and
    // the normal entry return reaches it too. Serialise them so a terminating
    // thread cannot close a registry while another thread is walking it.
    static std::mutex shutdown_mutex;
    std::lock_guard<std::mutex> shutdown_lock(shutdown_mutex);

    nirq::runtime::shutdown_scheduler(true);
    nirq::runtime::drain_gc_finalizers(true);
    nirq::runtime::release_file_resources(true);
    nirq::runtime::release_mapping_resources(true);
    nirq::runtime::release_mutex_resources(true);
}

// Termination path for system.exit. It must not wait for an operation lock held
// by another thread; the OS reclaims anything still busy.
extern "C" void nrq_runtime_shutdown_for_exit(void) {
    nirq::runtime::shutdown_scheduler(false);
    nirq::runtime::release_file_resources(false);
    nirq::runtime::release_mapping_resources(false);
    nirq::runtime::release_mutex_resources(false);
}

// Console input: reads one line from stdin descriptor 0, stripping trailing
// '\r' and '\n'. Writes byte count to *out_bytes_read. Returns 0 on success or
// a Win32 error code on failure.
int32_t nrq_read_line(char* out_buf, size_t max_bytes, size_t* out_bytes_read) {
    if (!out_buf || max_bytes == 0) return ERROR_INVALID_PARAMETER;
    if (!descriptor_valid(0)) {
        if (out_bytes_read) *out_bytes_read = 0;
        out_buf[0] = '\0';
        return ERROR_INVALID_HANDLE;
    }
    size_t total = 0;
    while (total < max_bytes - 1) {
        char c = 0;
        ssize_t got = 0;
        do {
            got = ::read(0, &c, 1);
        } while (got < 0 && errno == EINTR);
        if (got <= 0) break;
        if (c == '\n') break;
        if (c == '\r') continue;
        out_buf[total++] = c;
    }
    out_buf[total] = '\0';
    if (out_bytes_read) *out_bytes_read = total;
    return 0;
}

char* nrq_input_line(const char* prompt) {
    if (prompt != nullptr && descriptor_valid(1)) {
        size_t prompt_bytes = 0;
        while (prompt[prompt_bytes] != '\0') ++prompt_bytes;
        if (prompt_bytes > 0) write_all(1, prompt, prompt_bytes);
    }

    size_t capacity = 256;
    char* buffer = static_cast<char*>(std::malloc(capacity));
    if (!buffer) return nrq_owned_text_allocate(1);
    buffer[0] = '\0';
    size_t length = 0;

    for (;;) {
        char chunk[1024];
        size_t got = 0;
        const int32_t status = nrq_read_line(chunk, sizeof(chunk), &got);
        if (length + got + 1 > capacity) {
            size_t wanted = capacity;
            while (wanted < length + got + 1) wanted *= 2;
            char* grown = static_cast<char*>(std::realloc(buffer, wanted));
            if (!grown) {
                std::free(buffer);
                return nrq_owned_text_allocate(1);
            }
            buffer = grown;
            capacity = wanted;
        }
        std::memcpy(buffer + length, chunk, got);
        length += got;
        buffer[length] = '\0';
        if (status != 0 || got + 1 < sizeof(chunk)) break;
    }

    char* owned = nrq_owned_text_allocate(static_cast<int64_t>(length) + 1);
    if (owned) {
        std::memcpy(owned, buffer, length);
        owned[length] = '\0';
    }
    std::free(buffer);
    return owned;
}

}  // extern "C"
