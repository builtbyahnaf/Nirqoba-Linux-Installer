// runtime/src/system_linux.cpp
// Linux implementation of the System, Time and process-information runtime
// functions behind `lib/std/system.nrqba`.
//
// The Windows implementation reads hardware information through Win32 and
// DXGI. Linux reads the equivalent values from the kernel: sysconf, /proc and
// CPUID. Device (GPU) memory reporting has no portable Linux equivalent
// without a driver query, so it reports 0 rather than guessing.

#include "nirqoba/runtime/system.h"
#include "nirqoba/runtime/io.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#  include <cpuid.h>
#endif

namespace {

int64_t monotonic_scaled(uint64_t scale) {
    struct timespec ts {};
    if (::clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    const uint64_t seconds = static_cast<uint64_t>(ts.tv_sec);
    const uint64_t nanos = static_cast<uint64_t>(ts.tv_nsec);
    const uint64_t whole = seconds * scale;
    const uint64_t fraction = (nanos * scale) / 1000000000ULL;
    return static_cast<int64_t>(whole + fraction);
}

uint64_t read_total_memory_bytes() {
    std::FILE* file = std::fopen("/proc/meminfo", "r");
    if (file != nullptr) {
        char line[256];
        while (std::fgets(line, sizeof(line), file) != nullptr) {
            unsigned long long value = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &value) == 1) {
                std::fclose(file);
                return static_cast<uint64_t>(value) * 1024ULL;
            }
        }
        std::fclose(file);
    }
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    }
    return 0;
}

uint64_t read_process_resident_bytes() {
    std::FILE* file = std::fopen("/proc/self/statm", "r");
    if (file == nullptr) return 0;
    unsigned long long size = 0;
    unsigned long long resident = 0;
    const int matched = std::fscanf(file, "%llu %llu", &size, &resident);
    std::fclose(file);
    if (matched < 2) return 0;
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size <= 0) return 0;
    return static_cast<uint64_t>(resident) * static_cast<uint64_t>(page_size);
}

uint32_t count_process_threads() {
    DIR* directory = ::opendir("/proc/self/task");
    if (directory == nullptr) return 0;
    uint32_t count = 0;
    while (struct dirent* entry = ::readdir(directory)) {
        if (std::strcmp(entry->d_name, ".") == 0 ||
            std::strcmp(entry->d_name, "..") == 0) {
            continue;
        }
        ++count;
    }
    ::closedir(directory);
    return count;
}

}  // namespace

extern "C" {

// A cycle counter for measurement: milliseconds are too coarse to compare
// cache-resident scans, and cycles remove both the clock resolution and the
// per-call overhead from the ratio.
int64_t nrq_time_cycles(void) {
#if defined(__x86_64__) || defined(__i386__)
    return static_cast<int64_t>(__builtin_ia32_rdtsc());
#else
    return monotonic_scaled(1000000000ULL);
#endif
}

int64_t nrq_time_now_ms(void) {
    struct timespec ts {};
    if (::clock_gettime(CLOCK_REALTIME, &ts) != 0) return 0;
    return static_cast<int64_t>(ts.tv_sec) * 1000 +
           static_cast<int64_t>(ts.tv_nsec) / 1000000;
}

int64_t nrq_time_now_us(void) {
    return monotonic_scaled(1000000ULL);
}

int64_t nrq_time_now_ns(void) {
    return monotonic_scaled(1000000000ULL);
}

// The C runtime owns the environment block, so the pointer is valid for the
// lifetime of the process unless the program itself rewrites the environment;
// the language only reads it, which is why the result is a borrowed `string`
// and never released.
const char* nrq_env_get(const char* name) {
    if (!name) return nullptr;
    return std::getenv(name);
}

int32_t nrq_system_cpu_count(void) {
    const long online = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (online > 0) return static_cast<int32_t>(online);
    const long configured = ::sysconf(_SC_NPROCESSORS_CONF);
    return configured > 0 ? static_cast<int32_t>(configured) : 0;
}

uint32_t nrq_system_thread_count(void) {
    return count_process_threads();
}

uint64_t nrq_system_cpu_features(void) {
    uint64_t features = 0;
#if defined(__x86_64__) || defined(__i386__)
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        // SSE2 is the x86-64 baseline; mirror the Windows SSE2 bit.
        if ((edx & (1u << 26)) != 0) features |= 1ull << 0;
        if ((ecx & (1u << 28)) != 0) features |= 1ull << 1;  // AVX
    }
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        if ((ebx & (1u << 5)) != 0) features |= 1ull << 2;  // AVX2
    }
#elif defined(__aarch64__)
    // AArch64 always has NEON; report the baseline bit so callers that test
    // feature availability treat the platform as vector-capable.
    features |= 1ull << 0;
#endif
    return features;
}

uint64_t nrq_system_total_bytes(void) {
    return read_total_memory_bytes();
}

uint64_t nrq_system_device_memory_total_bytes(void) {
    return 0;
}

uint64_t nrq_system_device_memory_used_bytes(void) {
    return 0;
}

uint64_t nrq_system_used_bytes(void) {
    return read_process_resident_bytes();
}

void nrq_system_exit(int32_t exit_code) {
    // system.exit is a normal termination request, not an abnormal crash. Retire
    // native resources without waiting for a lock held by another thread; the OS
    // reclaims anything still busy. No language code runs after this point, so
    // borrowed process-lifetime strings remain valid until termination.
    nrq_runtime_shutdown_for_exit();
    ::_exit(static_cast<int>(exit_code));
}

}  // extern "C"
