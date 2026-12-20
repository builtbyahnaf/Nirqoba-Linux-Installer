#include "payload_reader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <vector>

namespace nirqo::installer {
namespace {

uint64_t ReadU64Le(const uint8_t* p) {
    uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return value;
}

}  // namespace

uint64_t Fnv1a64(const uint8_t* data, size_t size) {
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < size; ++i) {
        hash ^= static_cast<uint64_t>(data[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

PayloadReader::~PayloadReader() { Release(); }

void PayloadReader::Release() {
    if (mapping_ && mapping_ != MAP_FAILED) {
        ::munmap(mapping_, mapping_size_);
    }
    mapping_ = nullptr;
    mapping_size_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    view_ = PayloadView{};
}

bool PayloadReader::MapFd(int fd, const std::string& label, bool allow_footer,
                          std::string& out_error) {
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        out_error = "Cannot inspect " + label + ": " + std::strerror(errno);
        return false;
    }
    if (st.st_size <= 0) {
        out_error = label + " is empty.";
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    void* mapping = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapping == MAP_FAILED) {
        out_error = "Cannot map " + label + ": " + std::strerror(errno);
        return false;
    }

    const uint8_t* bytes = static_cast<const uint8_t*>(mapping);
    size_t payload_offset = 0;
    size_t payload_size = 0;
    bool has_footer = false;

    if (file_size >= kPayloadFooterSize) {
        const uint8_t* footer = bytes + file_size - kPayloadFooterSize;
        if (std::memcmp(footer, kPayloadFooterMagic, 8) == 0) {
            has_footer = true;
            const uint64_t offset = ReadU64Le(footer + 8);
            const uint64_t length = ReadU64Le(footer + 16);
            const uint64_t checksum = ReadU64Le(footer + 24);
            const uint64_t payload_region = file_size - kPayloadFooterSize;
            if (offset > payload_region || length > payload_region - offset ||
                offset + length != payload_region) {
                ::munmap(mapping, file_size);
                out_error = label + " has an invalid embedded payload footer.";
                return false;
            }
            if (length < 8) {
                ::munmap(mapping, file_size);
                out_error = label + " embedded payload is too small.";
                return false;
            }
            payload_offset = static_cast<size_t>(offset);
            payload_size = static_cast<size_t>(length);
            const uint64_t actual = Fnv1a64(bytes + payload_offset, payload_size);
            if (actual != checksum) {
                ::munmap(mapping, file_size);
                out_error = label + " embedded payload failed its integrity check.";
                return false;
            }
        }
    }

    if (!has_footer) {
        if (!allow_footer) {
            ::munmap(mapping, file_size);
            out_error = label + " does not contain an appended NRQB payload.";
            return false;
        }
        if (file_size < 8 || std::memcmp(bytes, "NRQB", 4) != 0) {
            ::munmap(mapping, file_size);
            out_error = label + " is not a valid NRQB payload.";
            return false;
        }
        payload_offset = 0;
        payload_size = file_size;
    }

    mapping_ = mapping;
    mapping_size_ = file_size;
    view_.data = bytes + payload_offset;
    view_.size = payload_size;
    return true;
}

bool PayloadReader::LoadEmbedded(std::string& out_error) {
    Release();
    out_error.clear();
    source_ = "embedded";

    std::vector<char> path(1024, '\0');
    for (;;) {
        const ssize_t n = ::readlink("/proc/self/exe", path.data(), path.size() - 1);
        if (n < 0) {
            out_error = std::string("Cannot resolve the installer executable path: ") +
                        std::strerror(errno);
            return false;
        }
        if (static_cast<size_t>(n) < path.size() - 1) {
            path[static_cast<size_t>(n)] = '\0';
            break;
        }
        if (path.size() >= 65536) {
            out_error = "Installer executable path is unexpectedly long.";
            return false;
        }
        path.resize(path.size() * 2, '\0');
    }

    fd_ = ::open(path.data(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) {
        out_error = "Cannot open installer executable '" + std::string(path.data()) +
                    "': " + std::strerror(errno);
        return false;
    }
    if (!MapFd(fd_, "installer executable", false, out_error)) {
        Release();
        return false;
    }
    // The mapping remains valid after closing the descriptor.
    ::close(fd_);
    fd_ = -1;
    return true;
}

bool PayloadReader::LoadFile(const std::string& path, std::string& out_error) {
    Release();
    out_error.clear();
    source_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) {
        out_error = "Cannot open payload '" + path + "': " + std::strerror(errno);
        return false;
    }
    if (!MapFd(fd_, "payload '" + path + "'", true, out_error)) {
        Release();
        return false;
    }
    ::close(fd_);
    fd_ = -1;
    return true;
}

}  // namespace nirqo::installer
