// POSIX implementation of the Win32 error-code bridge used by the Linux
// runtime. The public runtime boundary keeps the documented Win32 error codes
// (2, 3, 5, 6, 8, 80, 87, 183, 203, 267, ...) and error-message contract so
// language-level stdlib code behaves identically on both platforms.
#pragma once

#include <cstddef>
#include <cstdint>
#include <ctime>
#include <string>

namespace nirq::posix {

// Translates a POSIX errno value to the closest Win32 error code used by the
// runtime's public C ABI. Never returns 0 for an error argument; returns
// ERROR_GEN_FAILURE (31) for unknown values.
int32_t win32_from_errno(int error) noexcept;

// Saves the current errno as a Win32 code. Call immediately after a failed
// POSIX call (before any other library call can overwrite errno).
int32_t win32_from_last_errno() noexcept;

// Human-readable text for a Win32 error code. Uses the standard Win32 message
// table for known values and "Windows error N" otherwise. Code 0 is "Success".
std::string win32_error_text(int32_t code);

// Allocates a malloc-compatible copy of an error message. Returns nullptr only
// on allocation failure.
char* allocate_error_message(int32_t code);

// Allocates a malloc-compatible copy of arbitrary bytes plus a trailing NUL.
// Returns nullptr on allocation failure (including size overflow).
char* duplicate_bytes(const char* data, std::size_t length);

// Allocates a malloc-compatible copy of a NUL-terminated string.
char* duplicate_cstr(const char* text, std::size_t length);

// Converts a POSIX timespec to Unix milliseconds without overflowing int64.
int64_t timespec_to_unix_ms(const struct timespec& ts) noexcept;

}  // namespace nirq::posix
