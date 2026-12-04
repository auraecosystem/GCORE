#include "gcore/memory/memory_resource.hpp"
#include <new>
#include <utility>
namespace gcore::memory {
namespace {
Status memory_error(StatusCode code, const char* message) { return Status::error(code, message); }
bool valid_alignment(std::size_t alignment) noexcept {
    return alignment >= alignof(std::max_align_t) && (alignment & (alignment - 1U)) == 0U;
}
}
Buffer::Buffer(std::shared_ptr<MemoryResource> resource, void* data,
               std::size_t bytes, std::size_t alignment) noexcept
    : resource_(std::move(resource)), data_(data), bytes_(bytes), alignment_(alignment) {}
Buffer::~Buffer() { reset(); }
Buffer::Buffer(Buffer&& other) noexcept
    : resource_(std::move(other.resource_)), data_(other.data_),
      bytes_(other.bytes_), alignment_(other.alignment_) {
    other.data_ = nullptr; other.bytes_ = 0; other.alignment_ = 0;
}
Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        reset(); resource_ = std::move(other.resource_); data_ = other.data_;
        bytes_ = other.bytes_; alignment_ = other.alignment_;
        other.data_ = nullptr; other.bytes_ = 0; other.alignment_ = 0;
    }
    return *this;
}
Status Buffer::create(std::shared_ptr<MemoryResource> resource, std::size_t bytes,
                      std::size_t alignment, Buffer* output) {
    if (!output) return memory_error(StatusCode::invalid_argument, "buffer output must not be null");
    if (!resource) return memory_error(StatusCode::invalid_argument, "buffer requires a memory resource");
    if (bytes == 0U) return memory_error(StatusCode::invalid_argument, "zero-byte buffers are not supported");
    void* allocation = nullptr;
    const Status status = resource->allocate(bytes, alignment, &allocation);
    if (!status.is_ok()) return status;
    if (!allocation) return memory_error(StatusCode::backend_error, "memory resource returned success without an allocation");
    Buffer replacement(std::move(resource), allocation, bytes, alignment);
    *output = std::move(replacement);
    return Status::ok();
}
void Buffer::reset() noexcept {
    if (data_ && resource_) resource_->deallocate(data_, bytes_, alignment_);
    data_ = nullptr; bytes_ = 0; alignment_ = 0; resource_.reset();
}
Status HostMemoryResource::allocate(std::size_t bytes, std::size_t alignment, void** output) {
    if (!output) return memory_error(StatusCode::invalid_argument, "allocation output pointer must not be null");
    *output = nullptr;
    if (bytes == 0U || !valid_alignment(alignment))
        return memory_error(StatusCode::invalid_argument, "host allocation requires nonzero bytes and power-of-two alignment");
    void* allocation = ::operator new(bytes, std::align_val_t(alignment), std::nothrow);
    if (!allocation) return memory_error(StatusCode::backend_error, "host memory allocation failed");
    *output = allocation;
    return Status::ok();
}
void HostMemoryResource::deallocate(void* pointer, std::size_t, std::size_t alignment) noexcept {
    if (pointer) ::operator delete(pointer, std::align_val_t(alignment));
}
} // namespace gcore::memory
