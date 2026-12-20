// runtime/src/args_linux.cpp
// Linux/POSIX implementation of the process argument bridge.
//
// The descriptor is process-owned static storage, not a heap allocation. It is
// built once by the compiler-emitted entry wrapper and lives until process
// exit; program code never frees it.
//
// `nrq_args_build` keeps the CRT-provided argv pointers without copying.
// `nrq_args_build_unicode` reconstructs the process's exact argument bytes from
// /proc/self/cmdline, which on Linux is the kernel-provided argv split by NUL
// bytes. That keeps arguments verbatim regardless of locale conversion.

#include "nirqoba/runtime/args.h"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

using namespace std;

static const char kEmptyString[] = "";
static NrqStringArray g_arguments;
static vector<string> g_unicode_storage;
static vector<const char*> g_unicode_items;

namespace {

bool read_proc_cmdline(std::vector<char>& out) {
    out.clear();
    const int fd = ::open("/proc/self/cmdline", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buffer[4096];
    for (;;) {
        ssize_t got = ::read(fd, buffer, sizeof(buffer));
        if (got < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        if (got == 0) break;
        out.insert(out.end(), buffer, buffer + got);
    }
    ::close(fd);
    return true;
}

}  // namespace

extern "C" {

NrqStringArray* nrq_args_build(int32_t argc, const char* const* argv) {
    // Drop the executable path: program arguments start at argv[1].
    const int64_t count = argc > 1 ? static_cast<int64_t>(argc) - 1 : 0;
    g_arguments.length = count;
    g_arguments.items = (count > 0 && argv != nullptr) ? argv + 1 : nullptr;
    return &g_arguments;
}

// Entry wrapper bridge: parse the process's exact command line from the
// kernel-provided /proc/self/cmdline bytes so non-ASCII arguments survive.
NrqStringArray* nrq_args_build_unicode(void) {
    g_unicode_storage.clear();
    g_unicode_items.clear();
    std::vector<char> raw;
    if (read_proc_cmdline(raw) && !raw.empty()) {
        try {
            size_t index = 0;
            bool first = true;
            while (index < raw.size()) {
                size_t end = index;
                while (end < raw.size() && raw[end] != '\0') ++end;
                if (first) {
                    first = false;
                } else {
                    g_unicode_storage.emplace_back(raw.data() + index,
                                                   end - index);
                }
                index = end + 1;
            }
        } catch (...) {
            g_unicode_storage.clear();
        }
    }
    try {
        g_unicode_items.reserve(g_unicode_storage.size());
        for (const string& item : g_unicode_storage) {
            g_unicode_items.push_back(item.c_str());
        }
    } catch (...) {
        g_unicode_items.clear();
    }
    g_arguments.length = static_cast<int64_t>(g_unicode_items.size());
    g_arguments.items =
        g_unicode_items.empty() ? nullptr : g_unicode_items.data();
    return &g_arguments;
}

const NrqStringArray* nrq_args_current(void) {
    return &g_arguments;
}

int64_t nrq_args_length(const NrqStringArray* array) {
    return array ? array->length : 0;
}

const char* nrq_args_get(const NrqStringArray* array, int64_t index) {
    if (!array || !array->items) return kEmptyString;
    if (index < 0 || index >= array->length) return kEmptyString;
    const char* item = array->items[index];
    return item ? item : kEmptyString;
}

int64_t nrq_strlen(const char* text) {
    return text ? static_cast<int64_t>(std::strlen(text)) : 0;
}

}  // extern "C"
