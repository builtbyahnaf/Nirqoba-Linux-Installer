// =============================================================================
// Nirqoba Linux Installer - Embedded Payload Reader
// Reads the NRQB payload appended to the installer ELF by append_payload.py,
// or a standalone payload supplied with --payload for development/testing.
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace nirqo::installer {

struct PayloadView {
    const uint8_t* data = nullptr;
    size_t size = 0;

    bool valid() const { return data != nullptr && size != 0; }
};

constexpr size_t kPayloadFooterSize = 32;
constexpr const char* kPayloadFooterMagic = "NRQBPKG1";

uint64_t Fnv1a64(const uint8_t* data, size_t size);

class PayloadReader {
public:
    PayloadReader() = default;
    ~PayloadReader();

    PayloadReader(const PayloadReader&) = delete;
    PayloadReader& operator=(const PayloadReader&) = delete;

    // Loads the payload appended to /proc/self/exe.
    bool LoadEmbedded(std::string& out_error);

    // Loads a standalone payload file (raw NRQB or an ELF with appended payload).
    bool LoadFile(const std::string& path, std::string& out_error);

    PayloadView view() const { return view_; }
    const std::string& source() const { return source_; }

private:
    void Release();
    bool MapFd(int fd, const std::string& label, bool allow_footer,
               std::string& out_error);

    int fd_ = -1;
    void* mapping_ = nullptr;
    size_t mapping_size_ = 0;
    PayloadView view_;
    std::string source_;
};

}  // namespace nirqo::installer
