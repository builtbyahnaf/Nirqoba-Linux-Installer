// runtime/src/mapping_linux.cpp
// Deterministic Linux file mapping handles for the optional memory API.
//
// Mirrors mapping_windows.cpp: a live mapping owns a borrowed view of a file
// and is tracked by address so reads and writes validate ownership and bounds.
// Views are read-only or shared read/write mappings of the whole file.

#include "nirqoba/runtime/allocator.h"
#include "nirqoba/runtime/fatal.h"

#include "runtime_shutdown.h"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace std;

namespace {
struct Mapping {
  int fd = -1;
  void* view = nullptr;
  size_t bytes = 0;
  bool writable = false;
  bool closed = false;
  std::mutex operation_mutex;
};
std::mutex mapping_mutex;
std::unordered_map<void*, std::shared_ptr<Mapping>> mappings;

std::shared_ptr<Mapping> find_mapping(void* address) {
  std::lock_guard<std::mutex> lock(mapping_mutex);
  auto found = mappings.find(address);
  return found == mappings.end() ? nullptr : found->second;
}

void close_mapping_resources(Mapping& mapping) {
  if (mapping.closed) return;
  if (mapping.view != nullptr) {
    ::munmap(mapping.view, mapping.bytes);
    mapping.view = nullptr;
  }
  if (mapping.fd >= 0) {
    ::close(mapping.fd);
    mapping.fd = -1;
  }
  mapping.closed = true;
}
}  // namespace

namespace nirq::runtime {

void release_mapping_resources(bool wait) noexcept {
  std::vector<std::shared_ptr<Mapping>> doomed;
  {
    std::unique_lock<std::mutex> lock(mapping_mutex, std::defer_lock);
    if (wait) lock.lock();
    else if (!lock.try_lock()) return;
    doomed.reserve(mappings.size());
    for (auto& entry : mappings) doomed.push_back(std::move(entry.second));
    mappings.clear();
  }
  for (auto& mapping : doomed) {
    std::lock_guard<std::mutex> operation_lock(mapping->operation_mutex);
    close_mapping_resources(*mapping);
  }
}

}  // namespace nirq::runtime

extern "C" {

void* nrq_memory_map_file(const char* path, int32_t writable) {
  try {
    if (path == nullptr || path[0] == '\0') return nullptr;
    const int open_flags = writable ? O_RDWR : O_RDONLY;
    const int fd = ::open(path, open_flags | O_CLOEXEC);
    if (fd < 0) return nullptr;
    struct stat info {};
    if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size <= 0 ||
        static_cast<unsigned long long>(info.st_size) >
            static_cast<unsigned long long>(
                std::numeric_limits<size_t>::max())) {
      ::close(fd);
      return nullptr;
    }
    const size_t bytes = static_cast<size_t>(info.st_size);
    const int protection = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;
    void* address =
        ::mmap(nullptr, bytes, protection, MAP_SHARED, fd, 0);
    if (address == MAP_FAILED) {
      ::close(fd);
      return nullptr;
    }
    try {
      auto mapping = std::make_shared<Mapping>();
      mapping->fd = fd;
      mapping->view = address;
      mapping->bytes = bytes;
      mapping->writable = writable != 0;
      std::lock_guard<std::mutex> lock(mapping_mutex);
      if (!mappings.emplace(address, std::move(mapping)).second) {
        ::munmap(address, bytes);
        ::close(fd);
        return nullptr;
      }
    } catch (...) {
      ::munmap(address, bytes);
      ::close(fd);
      return nullptr;
    }
    return address;
  } catch (...) {
    return nullptr;
  }
}

int32_t nrq_memory_unmap_file(void* address) {
  if (!address) return 0;
  std::shared_ptr<Mapping> mapping = find_mapping(address);
  if (!mapping) return 0;
  {
    std::lock_guard<std::mutex> operation_lock(mapping->operation_mutex);
    if (mapping->closed) return 0;
    if (::munmap(mapping->view, mapping->bytes) != 0) return 0;
    mapping->view = nullptr;
    mapping->closed = true;
    if (mapping->fd >= 0) {
      ::close(mapping->fd);
      mapping->fd = -1;
    }
  }
  std::lock_guard<std::mutex> lock(mapping_mutex);
  auto found = mappings.find(address);
  if (found != mappings.end() && found->second == mapping) mappings.erase(found);
  return 1;
}

uint64_t nrq_memory_mapping_size(void* address) {
  std::shared_ptr<Mapping> mapping = find_mapping(address);
  if (!mapping) return 0;
  std::lock_guard<std::mutex> operation_lock(mapping->operation_mutex);
  return mapping->closed ? 0 : static_cast<uint64_t>(mapping->bytes);
}

int32_t nrq_memory_mapping_read(void* address, size_t offset, size_t bytes,
                                void* output) {
  if (!output) return 0;
  std::shared_ptr<Mapping> mapping = find_mapping(address);
  if (!mapping) {
    nrq_runtime_fatal("mapped file read is outside a live mapping");
    return 0;
  }
  std::lock_guard<std::mutex> operation_lock(mapping->operation_mutex);
  if (mapping->closed || offset > mapping->bytes ||
      bytes > mapping->bytes - offset) {
    nrq_runtime_fatal("mapped file read is outside a live mapping");
    return 0;
  }
  if (bytes > 0) {
    std::memcpy(output, static_cast<const unsigned char*>(mapping->view) + offset,
                bytes);
  }
  return 1;
}

int32_t nrq_memory_mapping_write(void* address, size_t offset, size_t bytes,
                                 const void* input) {
  if (!input) return 0;
  std::shared_ptr<Mapping> mapping = find_mapping(address);
  if (!mapping) {
    nrq_runtime_fatal("mapped file write is invalid or outside a writable mapping");
    return 0;
  }
  std::lock_guard<std::mutex> operation_lock(mapping->operation_mutex);
  if (mapping->closed || !mapping->writable || offset > mapping->bytes ||
      bytes > mapping->bytes - offset) {
    nrq_runtime_fatal("mapped file write is invalid or outside a writable mapping");
    return 0;
  }
  if (bytes > 0) {
    std::memcpy(static_cast<unsigned char*>(mapping->view) + offset, input,
                bytes);
  }
  return 1;
}

}  // extern "C"
