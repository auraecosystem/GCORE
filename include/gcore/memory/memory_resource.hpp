#pragma once
#include <cstddef>
#include <memory>
#include "gcore/status.hpp"
namespace gcore::memory {
class MemoryResource {
public:
    virtual ~MemoryResource() = default;
    [[nodiscard]] virtual Status allocate(std::size_t bytes, std::size_t alignment, void** output) = 0;
    virtual void deallocate(void* pointer, std::size_t bytes, std::size_t alignment) noexcept = 0;
};
// Move-only RAII owner. The resource remains alive until its allocation is released.
class Buffer {
public:
    Buffer() = default;
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;
    [[nodiscard]] static Status create(std::shared_ptr<MemoryResource> resource,
                                       std::size_t bytes, std::size_t alignment,
                                       Buffer* output);
    [[nodiscard]] void* data() noexcept { return data_; }
    [[nodiscard]] const void* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
    [[nodiscard]] std::size_t alignment() const noexcept { return alignment_; }
    [[nodiscard]] bool valid() const noexcept { return data_ != nullptr; }
    void reset() noexcept;
private:
    Buffer(std::shared_ptr<MemoryResource> resource, void* data,
           std::size_t bytes, std::size_t alignment) noexcept;
    std::shared_ptr<MemoryResource> resource_;
    void* data_{nullptr};
    std::size_t bytes_{0};
    std::size_t alignment_{0};
};
// Initial implementation provides aligned host allocations only.
class HostMemoryResource final : public MemoryResource {
public:
    [[nodiscard]] Status allocate(std::size_t bytes, std::size_t alignment, void** output) override;
    void deallocate(void* pointer, std::size_t bytes, std::size_t alignment) noexcept override;
};
} // namespace gcore::memory
