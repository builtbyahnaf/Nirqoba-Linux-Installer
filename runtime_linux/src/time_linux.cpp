// runtime/src/time_linux.cpp
// Wall-clock UTC epoch timestamps, monotonic clocks, and thread sleep for Linux.
// Mirrors the contract of time.cpp (Windows): all timestamps are Unix epoch
// based and the monotonic clock never goes backwards.

#include "nirqoba/runtime/time_ops.h"

#include <cerrno>
#include <cstdint>
#include <ctime>

namespace {

int64_t clock_scaled(clockid_t clock_id, uint64_t scale) {
    struct timespec ts {};
    if (::clock_gettime(clock_id, &ts) != 0) return 0;
    const uint64_t seconds = static_cast<uint64_t>(ts.tv_sec);
    const uint64_t nanos = static_cast<uint64_t>(ts.tv_nsec);
    if (scale == 1000000000ULL) {
        return static_cast<int64_t>(seconds * 1000000000ULL + nanos);
    }
    const uint64_t whole = seconds * scale;
    const uint64_t fraction =
        (nanos * scale) / 1000000000ULL;
    return static_cast<int64_t>(whole + fraction);
}

}  // namespace

extern "C" {

int64_t nrq_wall_unix_us(void) {
    return clock_scaled(CLOCK_REALTIME, 1000000ULL);
}

int64_t nrq_wall_unix_ms(void) {
    return clock_scaled(CLOCK_REALTIME, 1000ULL);
}

int64_t nrq_wall_unix_sec(void) {
    struct timespec ts {};
    if (::clock_gettime(CLOCK_REALTIME, &ts) != 0) return 0;
    return static_cast<int64_t>(ts.tv_sec);
}

int64_t nrq_monotonic_ms(void) {
    return clock_scaled(CLOCK_MONOTONIC, 1000ULL);
}

int64_t nrq_monotonic_us(void) {
    return clock_scaled(CLOCK_MONOTONIC, 1000000ULL);
}

void nrq_time_sleep_ms(uint32_t ms) {
    if (ms == 0) return;
    struct timespec remaining {};
    remaining.tv_sec = static_cast<time_t>(ms / 1000u);
    remaining.tv_nsec =
        static_cast<long>((ms % 1000u) * 1000000ULL);
    while (::nanosleep(&remaining, &remaining) != 0 && errno == EINTR) {
        // Continue sleeping for the unelapsed remainder.
    }
}

}  // extern "C"
