#include "posix_errno_win32.h"

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>

namespace nirq::posix {
namespace {

struct ErrorEntry {
    int32_t code;
    const char* text;
};

constexpr ErrorEntry kMessages[] = {
    {0, "Success"},
    {1, "Incorrect function."},
    {2, "The system cannot find the file specified."},
    {3, "The system cannot find the path specified."},
    {4, "The system cannot open the file."},
    {5, "Access is denied."},
    {6, "The handle is invalid."},
    {8, "Not enough memory resources are available to process this command."},
    {9, "The storage control block address is invalid."},
    {12, "The access code is invalid."},
    {13, "The data is invalid."},
    {15, "The drive is not ready for use."},
    {18, "There are no more files."},
    {19, "The media is write protected."},
    {21, "The device is not ready."},
    {28, "The system cannot find the drive specified."},
    {31, "A device attached to the system is not functioning."},
    {32, "The process cannot access the file because it is being used by another process."},
    {33, "The process cannot access the file because another process has locked a portion of the file."},
    {38, "Reached the end of file."},
    {39, "The disk is full."},
    {50, "The request is not supported."},
    {80, "The file exists."},
    {82, "The system cannot create the directory or file."},
    {87, "The parameter is incorrect."},
    {112, "There is not enough space on the disk."},
    {122, "The data area passed to a system call is too small."},
    {123, "The filename, directory name, or volume label syntax is incorrect."},
    {131, "An attempt was made to move the file pointer before the beginning of the file."},
    {145, "The directory is not empty."},
    {183, "Cannot create a file when that file already exists."},
    {203, "The system cannot find the environment option that was entered."},
    {206, "The filename or extension is too long."},
    {232, "The pipe is being closed."},
    {233, "No process is on the other end of the pipe."},
    {267, "The directory name is invalid."},
    {995, "The operation was canceled."},
    {998, "Invalid access to memory location."},
    {1236, "The network connection was aborted by the local system."},
};

constexpr int32_t kGenericFailure = 31;

}  // namespace

int32_t win32_from_errno(int error) noexcept {
    switch (error) {
        case 0:
            return 0;
        case ENOENT:
        case ENOEXEC:
            return 2;
        case ENOTDIR:
            return 267;
        case EACCES:
        case EPERM:
        case EROFS:
            return 5;
        case EBADF:
            return 6;
        case ENOMEM:
            return 8;
        case EEXIST:
            return 80;
        case EINVAL:
            return 87;
        case EFBIG:
        case ENOSPC:
        case EDQUOT:
            return 112;
        case ENAMETOOLONG:
            return 206;
        case ENOTEMPTY:
            return 145;
        case EINTR:
            return 995;
        case EMFILE:
        case ENFILE:
            return 4;
        case EPIPE:
            return 232;
        case ENXIO:
        case ENODEV:
            return 2;
        case EISDIR:
            return 267;
        case ELOOP:
            return 1921;  // ERROR_CANT_RESOLVE_FILENAME
        case EOVERFLOW:
            return 223;  // ERROR_FILE_TOO_LARGE
        case EXDEV:
            return 17;  // ERROR_NOT_SAME_DEVICE
        default:
            return kGenericFailure;
    }
}

int32_t win32_from_last_errno() noexcept {
    const int saved = errno;
    return win32_from_errno(saved);
}

std::string win32_error_text(int32_t code) {
    for (const ErrorEntry& entry : kMessages) {
        if (entry.code == code) return std::string(entry.text);
    }
    return "Windows error " + std::to_string(static_cast<unsigned long>(
                                  static_cast<uint32_t>(code)));
}

char* allocate_error_message(int32_t code) {
    const std::string text = win32_error_text(code);
    return duplicate_cstr(text.data(), text.size());
}

char* duplicate_cstr(const char* text, std::size_t length) {
    if (length == std::numeric_limits<std::size_t>::max()) return nullptr;
    if (text == nullptr && length != 0) return nullptr;
    char* out = static_cast<char*>(std::malloc(length + 1));
    if (out == nullptr) return nullptr;
    if (length != 0) std::memcpy(out, text, length);
    out[length] = '\0';
    return out;
}

char* duplicate_bytes(const char* data, std::size_t length) {
    return duplicate_cstr(data, length);
}

int64_t timespec_to_unix_ms(const struct timespec& ts) noexcept {
    constexpr int64_t kMaxSeconds =
        std::numeric_limits<int64_t>::max() / 1000;
    constexpr int64_t kMinSeconds =
        std::numeric_limits<int64_t>::min() / 1000;
    int64_t seconds = static_cast<int64_t>(ts.tv_sec);
    if (seconds > kMaxSeconds) return std::numeric_limits<int64_t>::max();
    if (seconds < kMinSeconds) return std::numeric_limits<int64_t>::min();
    const int64_t millis = static_cast<int64_t>(ts.tv_nsec) / 1000000;
    if (seconds > 0 && millis > std::numeric_limits<int64_t>::max() - seconds * 1000)
        return std::numeric_limits<int64_t>::max();
    return seconds * 1000 + millis;
}

}  // namespace nirq::posix
