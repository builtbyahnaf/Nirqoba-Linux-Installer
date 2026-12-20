// runtime/src/glob_linux.cpp
// Linux/POSIX wildcard matching and filesystem globbing behind
// `lib/std/glob.nrqba`.
//
// Traversal is pattern-driven: each pattern walks only the directory shape its
// components describe, and every directory listing is cached in the request so
// multiple patterns and recursive `**` expansion never list the same directory
// twice. Results are collected in a byte-sorted set, which removes duplicates
// across overlapping patterns and gives deterministic UTF-8 byte ordering.

#include "nirqoba/runtime/glob.h"

#include "win32_errors_linux.h"
#include "posix_errno_win32.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <new>
#include <set>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct Component {
    std::string text;
    bool recursive = false;
    bool wildcard = false;
    bool explicit_dot = false;
};

struct CompiledPattern {
    bool absolute = false;
    std::string root;      // "/" for absolute patterns, "" for relative
    std::string base_dir;  // "." for relative, otherwise same as root
    std::vector<Component> comps;
};

struct DirEntry {
    std::string name;
    bool is_dir = false;
    bool hidden = false;
    bool reparse = false;
};

struct GlobRequest {
    bool include_hidden = false;
    std::vector<CompiledPattern> patterns;
    std::vector<CompiledPattern> excludes;
    std::unordered_map<std::string, std::vector<DirEntry>> cache;
    std::vector<std::string> results;
    bool ran = false;
};

bool ascii_ieq(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + 32);
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + 32);
        if (ca != cb) return false;
    }
    return true;
}

bool has_wildcard(const std::string& text) {
    return text.find('*') != std::string::npos ||
           text.find('?') != std::string::npos;
}

bool parse_pattern(const std::string& input, CompiledPattern& out) {
    out = CompiledPattern();
    if (input.empty()) return false;
    const std::string& p = input;
    size_t pos = 0;
    if (!p.empty() && p[0] == '/') {
        out.root = "/";
        out.base_dir = "/";
        out.absolute = true;
        while (pos < p.size() && p[pos] == '/') ++pos;
    } else {
        out.absolute = false;
        out.root.clear();
        out.base_dir = ".";
        pos = 0;
    }

    while (pos < p.size()) {
        while (pos < p.size() && p[pos] == '/') ++pos;
        if (pos >= p.size()) break;
        const size_t start = pos;
        while (pos < p.size() && p[pos] != '/') ++pos;
        std::string token = p.substr(start, pos - start);
        if (token == ".") continue;
        if (token == "..") return false;
        Component comp;
        comp.text = token;
        comp.recursive = (token == "**");
        comp.wildcard = has_wildcard(token) && !comp.recursive;
        comp.explicit_dot = !comp.text.empty() && comp.text[0] == '.';
        out.comps.push_back(std::move(comp));
    }
    if (out.comps.empty()) return false;
    return true;
}

std::string join_child(const std::string& parent, const std::string& child) {
    if (parent.empty()) return child;
    if (parent.back() == '/') return parent + child;
    return parent + "/" + child;
}

size_t utf8_next(const std::string& text, size_t pos) {
    if (pos >= text.size()) return text.size();
    const unsigned char lead = static_cast<unsigned char>(text[pos]);
    size_t length = 1;
    if ((lead & 0xE0) == 0xC0) {
        length = 2;
    } else if ((lead & 0xF0) == 0xE0) {
        length = 3;
    } else if ((lead & 0xF8) == 0xF0) {
        length = 4;
    }
    if (pos + length > text.size()) return pos + 1;
    for (size_t i = 1; i < length; ++i) {
        const unsigned char cont = static_cast<unsigned char>(text[pos + i]);
        if ((cont & 0xC0) != 0x80) return pos + 1;
    }
    return pos + length;
}

bool codepoint_ieq(const std::string& a, size_t ai,
                   const std::string& b, size_t bi) {
    const size_t a_next = utf8_next(a, ai);
    const size_t b_next = utf8_next(b, bi);
    const size_t a_len = a_next - ai;
    const size_t b_len = b_next - bi;
    if (a_len != b_len) return false;
    if (a_len == 1) {
        unsigned char ca = static_cast<unsigned char>(a[ai]);
        unsigned char cb = static_cast<unsigned char>(b[bi]);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + 32);
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + 32);
        return ca == cb;
    }
    return std::memcmp(a.data() + ai, b.data() + bi, a_len) == 0;
}

bool wildcard_component_match(const std::string& pattern,
                              const std::string& name) {
    size_t p = 0;
    size_t s = 0;
    size_t star_p = std::string::npos;
    size_t star_s = 0;
    while (s < name.size()) {
        if (p < pattern.size() && pattern[p] == '?') {
            p = utf8_next(pattern, p);
            s = utf8_next(name, s);
        } else if (p < pattern.size() && pattern[p] == '*') {
            star_p = p;
            p += 1;
            star_s = s;
        } else if (p < pattern.size() &&
                   codepoint_ieq(pattern, p, name, s)) {
            p = utf8_next(pattern, p);
            s = utf8_next(name, s);
        } else if (star_p != std::string::npos) {
            p = star_p + 1;
            star_s = utf8_next(name, star_s);
            s = star_s;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') ++p;
    return p == pattern.size();
}

bool hidden_dot_component(const std::string& name) {
    return !name.empty() && name[0] == '.';
}

bool match_component_sequence(const std::vector<Component>& comps, size_t pi,
                              const std::vector<std::string>& path, size_t ci,
                              std::vector<int8_t>& memo) {
    const size_t cols = path.size() + 1;
    const size_t index = pi * cols + ci;
    if (memo[index] != -1) return memo[index] != 0;
    bool result = false;
    if (pi == comps.size()) {
        result = (ci == path.size());
    } else if (comps[pi].recursive) {
        if (match_component_sequence(comps, pi + 1, path, ci, memo)) {
            result = true;
        } else if (ci < path.size() &&
                   !hidden_dot_component(path[ci])) {
            result = match_component_sequence(comps, pi, path, ci + 1, memo);
        }
    } else if (ci < path.size()) {
        const Component& comp = comps[pi];
        const bool hidden = hidden_dot_component(path[ci]);
        if ((!hidden || comp.explicit_dot || !comp.wildcard) &&
            wildcard_component_match(comp.text, path[ci])) {
            result = match_component_sequence(comps, pi + 1, path, ci + 1,
                                              memo);
        }
    }
    memo[index] = result ? 1 : 0;
    return result;
}

bool match_full(const CompiledPattern& pattern,
                const std::vector<std::string>& comps) {
    const size_t cols = comps.size() + 1;
    std::vector<int8_t> memo((pattern.comps.size() + 1) * cols, -1);
    return match_component_sequence(pattern.comps, 0, comps, 0, memo);
}

bool match_absolute_suffix(const CompiledPattern& pattern,
                           const std::vector<std::string>& comps) {
    if (pattern.comps.empty()) return false;
    const size_t cols = comps.size() + 1;
    std::vector<int8_t> memo((pattern.comps.size() + 1) * cols, -1);
    for (size_t start = 0; start <= comps.size(); ++start) {
        if (start == comps.size()) continue;
        if (match_component_sequence(pattern.comps, 0, comps, start, memo)) {
            return true;
        }
    }
    return false;
}

bool compile_literal_path(const std::string& path, bool& absolute,
                          std::string& root,
                          std::vector<std::string>& comps) {
    CompiledPattern parsed;
    if (!parse_pattern(path, parsed)) return false;
    absolute = parsed.absolute;
    root = parsed.root;
    comps.clear();
    comps.reserve(parsed.comps.size());
    for (const Component& comp : parsed.comps) {
        comps.push_back(comp.text);
    }
    return true;
}

std::vector<DirEntry> list_directory_uncached(const std::string& directory) {
    std::vector<DirEntry> entries;
    DIR* dir = ::opendir(directory.c_str());
    if (dir == nullptr) return entries;
    for (;;) {
        errno = 0;
        struct dirent* raw = ::readdir(dir);
        if (raw == nullptr) break;
        const char* name = raw->d_name;
        if (std::strcmp(name, ".") == 0 || std::strcmp(name, "..") == 0) {
            continue;
        }
        DirEntry entry;
        entry.name = name;
        entry.hidden = hidden_dot_component(entry.name);
        if (raw->d_type == DT_DIR) {
            entry.is_dir = true;
        } else if (raw->d_type == DT_LNK) {
            entry.reparse = true;
        } else if (raw->d_type == DT_UNKNOWN) {
            struct stat info {};
            const std::string full = join_child(directory, entry.name);
            if (::lstat(full.c_str(), &info) == 0) {
                entry.is_dir = S_ISDIR(info.st_mode);
                entry.reparse = S_ISLNK(info.st_mode);
            }
        }
        entries.push_back(std::move(entry));
    }
    ::closedir(dir);
    std::sort(entries.begin(), entries.end(),
              [](const DirEntry& a, const DirEntry& b) {
                  return a.name < b.name;
              });
    return entries;
}

const std::vector<DirEntry>& list_directory(GlobRequest& request,
                                            const std::string& directory) {
    auto found = request.cache.find(directory);
    if (found != request.cache.end()) return found->second;
    std::vector<DirEntry> entries = list_directory_uncached(directory);
    auto inserted =
        request.cache.emplace(directory, std::move(entries));
    return inserted.first->second;
}

void collect_under(GlobRequest& request, const std::string& fs_dir,
                   const std::string& out_path, std::set<std::string>& matches);

void traverse(GlobRequest& request, const CompiledPattern& pattern, size_t pi,
              const std::string& fs_dir, const std::string& out_path,
              std::set<std::string>& matches) {
    if (pi >= pattern.comps.size()) return;
    const Component& comp = pattern.comps[pi];
    const std::vector<DirEntry>& entries =
        list_directory(request, fs_dir);

    if (comp.recursive) {
        if (pi + 1 == pattern.comps.size()) {
            collect_under(request, fs_dir, out_path, matches);
            return;
        }
        // Zero directories consumed by **.
        traverse(request, pattern, pi + 1, fs_dir, out_path, matches);
        // One or more directories consumed by **.
        for (const DirEntry& entry : entries) {
            if (!request.include_hidden && entry.hidden) continue;
            if (!entry.is_dir || entry.reparse) continue;
            const std::string child_fs = join_child(fs_dir, entry.name);
            const std::string child_out = join_child(out_path, entry.name);
            traverse(request, pattern, pi, child_fs, child_out, matches);
        }
        return;
    }

    const bool is_last = (pi + 1 == pattern.comps.size());
    for (const DirEntry& entry : entries) {
        if (!request.include_hidden && entry.hidden && comp.wildcard &&
            !comp.explicit_dot) {
            continue;
        }
        if (!wildcard_component_match(comp.text, entry.name)) continue;
        const std::string child_out = join_child(out_path, entry.name);
        if (is_last) {
            matches.insert(child_out);
        } else if (entry.is_dir && !entry.reparse) {
            const std::string child_fs = join_child(fs_dir, entry.name);
            traverse(request, pattern, pi + 1, child_fs, child_out, matches);
        }
    }
}

void collect_under(GlobRequest& request, const std::string& fs_dir,
                   const std::string& out_path, std::set<std::string>& matches) {
    const std::vector<DirEntry>& entries =
        list_directory(request, fs_dir);
    for (const DirEntry& entry : entries) {
        if (!request.include_hidden && entry.hidden) continue;
        const std::string child_out = join_child(out_path, entry.name);
        matches.insert(child_out);
        if (entry.is_dir && !entry.reparse) {
            const std::string child_fs = join_child(fs_dir, entry.name);
            collect_under(request, child_fs, child_out, matches);
        }
    }
}

bool is_excluded(const GlobRequest& request, const std::string& candidate) {
    if (request.excludes.empty()) return false;
    bool candidate_abs = false;
    std::string candidate_root;
    std::vector<std::string> candidate_comps;
    if (!compile_literal_path(candidate, candidate_abs, candidate_root,
                             candidate_comps)) {
        return false;
    }
    for (const CompiledPattern& exclude : request.excludes) {
        if (exclude.absolute) {
            if (!candidate_abs) continue;
            if (!ascii_ieq(exclude.root, candidate_root)) continue;
            if (match_full(exclude, candidate_comps)) return true;
        } else if (!candidate_abs) {
            if (match_full(exclude, candidate_comps)) return true;
        } else {
            // Relative excludes match a suffix of absolute results.
            if (match_absolute_suffix(exclude, candidate_comps)) return true;
        }
    }
    return false;
}

}  // namespace

extern "C" {

int32_t nrq_glob_match(const char* pattern, const char* path) {
    if (pattern == nullptr || path == nullptr) return 0;
    CompiledPattern compiled_pattern;
    CompiledPattern compiled_path;
    if (!parse_pattern(pattern, compiled_pattern)) return 0;
    if (!parse_pattern(path, compiled_path)) return 0;
    if (compiled_pattern.absolute != compiled_path.absolute) return 0;
    if (!ascii_ieq(compiled_pattern.root, compiled_path.root)) return 0;
    std::vector<std::string> comps;
    comps.reserve(compiled_path.comps.size());
    for (const Component& comp : compiled_path.comps) {
        comps.push_back(comp.text);
    }
    return match_full(compiled_pattern, comps) ? 1 : 0;
}

void* nrq_glob_request_create(int32_t include_hidden) {
    try {
        auto* request = new GlobRequest();
        request->include_hidden = include_hidden != 0;
        return request;
    } catch (...) {
        return nullptr;
    }
}

int32_t nrq_glob_request_add_pattern(void* handle, const char* pattern) {
    if (handle == nullptr || pattern == nullptr) {
        return ERROR_INVALID_PARAMETER;
    }
    auto* request = static_cast<GlobRequest*>(handle);
    CompiledPattern compiled;
    try {
        if (!parse_pattern(pattern, compiled)) {
            return ERROR_INVALID_PARAMETER;
        }
        request->patterns.push_back(std::move(compiled));
    } catch (...) {
        return ERROR_NOT_ENOUGH_MEMORY;
    }
    return 0;
}

int32_t nrq_glob_request_add_exclude(void* handle, const char* pattern) {
    if (handle == nullptr || pattern == nullptr) {
        return ERROR_INVALID_PARAMETER;
    }
    auto* request = static_cast<GlobRequest*>(handle);
    CompiledPattern compiled;
    try {
        if (!parse_pattern(pattern, compiled)) {
            return ERROR_INVALID_PARAMETER;
        }
        request->excludes.push_back(std::move(compiled));
    } catch (...) {
        return ERROR_NOT_ENOUGH_MEMORY;
    }
    return 0;
}

int32_t nrq_glob_request_run(void* handle) {
    if (handle == nullptr) return ERROR_INVALID_PARAMETER;
    auto* request = static_cast<GlobRequest*>(handle);
    try {
        std::set<std::string> matches;
        for (const CompiledPattern& pattern : request->patterns) {
            const std::string out_prefix =
                pattern.absolute ? pattern.root : std::string();
            traverse(*request, pattern, 0, pattern.base_dir, out_prefix,
                     matches);
        }
        request->results.clear();
        request->results.reserve(matches.size());
        for (const std::string& match : matches) {
            if (!is_excluded(*request, match)) {
                request->results.push_back(match);
            }
        }
        request->ran = true;
    } catch (...) {
        return ERROR_NOT_ENOUGH_MEMORY;
    }
    return 0;
}

int64_t nrq_glob_request_count(const void* handle) {
    if (handle == nullptr) return 0;
    const auto* request = static_cast<const GlobRequest*>(handle);
    if (!request->ran) return 0;
    return static_cast<int64_t>(request->results.size());
}

const char* nrq_glob_request_entry(const void* handle, int64_t index) {
    if (handle == nullptr || index < 0) return "";
    const auto* request = static_cast<const GlobRequest*>(handle);
    if (!request->ran || static_cast<size_t>(index) >= request->results.size()) {
        return "";
    }
    return request->results[static_cast<size_t>(index)].c_str();
}

void nrq_glob_request_free(void* handle) {
    delete static_cast<GlobRequest*>(handle);
}

}  // extern "C"
