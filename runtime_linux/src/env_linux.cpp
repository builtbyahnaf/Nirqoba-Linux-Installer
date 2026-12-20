// runtime/src/env_linux.cpp
// Linux/POSIX implementation of the runtime environment bridge.
//
// Names and values are passed through the process environment as UTF-8 bytes.
// `nrq_env_has` still separates an unset variable (`ERROR_ENVVAR_NOT_FOUND`,
// code 203) from a variable explicitly set to the empty string, and
// `nrq_env_exit` flushes standard streams before terminating.

#include "nirqoba/runtime/env.h"

#include "win32_errors_linux.h"
#include "posix_errno_win32.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

extern char** environ;

namespace {

thread_local int32_t g_nrq_env_last_error = 0;

int32_t remember_env_error(int32_t code) {
    g_nrq_env_last_error = code;
    return code;
}

bool valid_env_name(const char* name) {
    if (name == nullptr || name[0] == '\0') return false;
    return std::strchr(name, '=') == nullptr;
}

struct EnvEntryRecord {
    std::string name;
    std::string value;
};

struct NrqEnvList {
    std::vector<EnvEntryRecord> entries;
};

char* duplicate_cstr(const char* text) {
    if (text == nullptr) text = "";
    const std::size_t length = std::strlen(text);
    return nirq::posix::duplicate_cstr(text, length);
}

}  // namespace

extern "C" {

int32_t nrq_env_read(const char* name, void** out_value) {
    if (out_value == nullptr) return remember_env_error(ERROR_INVALID_PARAMETER);
    *out_value = nullptr;
    if (name == nullptr) return remember_env_error(ERROR_INVALID_PARAMETER);
    if (!valid_env_name(name)) {
        return remember_env_error(ERROR_INVALID_PARAMETER);
    }

    errno = 0;
    const char* value = std::getenv(name);
    if (value == nullptr) {
        // getenv returns null both for an unset variable and (on some libcs)
        // when the environment cannot be searched; distinguish the latter by
        // checking errno.
        if (errno != 0) {
            return remember_env_error(nirq::posix::win32_from_errno(errno));
        }
        return remember_env_error(ERROR_ENVVAR_NOT_FOUND);
    }

    char* copy = duplicate_cstr(value);
    if (copy == nullptr) {
        return remember_env_error(ERROR_NOT_ENOUGH_MEMORY);
    }
    *out_value = copy;
    return 0;
}

int32_t nrq_env_has(const char* name) {
    if (name == nullptr || name[0] == '\0') return 0;
    void* value = nullptr;
    const int32_t status = nrq_env_read(name, &value);
    if (value != nullptr) std::free(value);
    return status == 0 ? 1 : 0;
}

int32_t nrq_env_set(const char* name, const char* value) {
    if (name == nullptr) return remember_env_error(ERROR_INVALID_PARAMETER);
    if (!valid_env_name(name)) {
        return remember_env_error(ERROR_INVALID_PARAMETER);
    }
    if (::setenv(name, value != nullptr ? value : "", 1) != 0) {
        return remember_env_error(
            nirq::posix::win32_from_errno(errno));
    }
    return 0;
}

int32_t nrq_env_remove(const char* name) {
    if (name == nullptr) return remember_env_error(ERROR_INVALID_PARAMETER);
    if (!valid_env_name(name)) {
        return remember_env_error(ERROR_INVALID_PARAMETER);
    }
    if (nrq_env_has(name) == 0) {
        return remember_env_error(ERROR_ENVVAR_NOT_FOUND);
    }
    if (::unsetenv(name) != 0) {
        return remember_env_error(
            nirq::posix::win32_from_errno(errno));
    }
    return 0;
}

void* nrq_env_list_open(void) {
    if (environ == nullptr) {
        remember_env_error(ERROR_ENVVAR_NOT_FOUND);
        return nullptr;
    }
    auto* list = new (std::nothrow) NrqEnvList();
    if (list == nullptr) {
        remember_env_error(ERROR_NOT_ENOUGH_MEMORY);
        return nullptr;
    }
    try {
        for (char** entry = environ; *entry != nullptr; ++entry) {
            const char* text = *entry;
            if (text == nullptr || text[0] == '\0') continue;
            const char* separator = std::strchr(text, '=');
            if (separator == nullptr || separator == text) continue;
            EnvEntryRecord record;
            record.name.assign(text, static_cast<size_t>(separator - text));
            record.value.assign(separator + 1);
            list->entries.push_back(std::move(record));
        }
        std::sort(list->entries.begin(), list->entries.end(),
                  [](const EnvEntryRecord& a, const EnvEntryRecord& b) {
                      return a.name < b.name;
                  });
    } catch (...) {
        delete list;
        remember_env_error(ERROR_NOT_ENOUGH_MEMORY);
        return nullptr;
    }
    g_nrq_env_last_error = 0;
    return list;
}

int64_t nrq_env_list_count(const void* list_ptr) {
    if (list_ptr == nullptr) return 0;
    const auto* list = static_cast<const NrqEnvList*>(list_ptr);
    return static_cast<int64_t>(list->entries.size());
}

const char* nrq_env_list_name(const void* list_ptr, int64_t index) {
    if (list_ptr == nullptr || index < 0) return "";
    const auto* list = static_cast<const NrqEnvList*>(list_ptr);
    if (static_cast<size_t>(index) >= list->entries.size()) return "";
    return list->entries[static_cast<size_t>(index)].name.c_str();
}

const char* nrq_env_list_value(const void* list_ptr, int64_t index) {
    if (list_ptr == nullptr || index < 0) return "";
    const auto* list = static_cast<const NrqEnvList*>(list_ptr);
    if (static_cast<size_t>(index) >= list->entries.size()) return "";
    return list->entries[static_cast<size_t>(index)].value.c_str();
}

void nrq_env_list_free(void* list_ptr) {
    delete static_cast<NrqEnvList*>(list_ptr);
}

const char* nrq_env_cstr_view(const void* buffer) {
    return buffer != nullptr ? static_cast<const char*>(buffer) : "";
}

void nrq_env_free(void* buffer) {
    std::free(buffer);
}

int32_t nrq_env_last_error(void) {
    return g_nrq_env_last_error;
}

void nrq_env_exit(int64_t code) {
    std::fflush(nullptr);
    ::_exit(static_cast<int>(code & 0xff));
}

}  // extern "C"
