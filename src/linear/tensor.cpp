#include "gcore/linear/tensor.hpp"

#include <limits>
#include <new>
#include <utility>

namespace gcore::linear {

Status TensorDescriptor::contiguous(
    const std::vector<std::int64_t>& dimensions,
    TensorDescriptor* output) {
    if (output == nullptr) {
        return Status::error(StatusCode::invalid_argument,
                             "tensor descriptor output must not be null");
    }

    TensorDescriptor descriptor;
    try {
        descriptor.shape = dimensions;
        descriptor.strides.resize(dimensions.size());
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::invalid_state,
                             "tensor descriptor allocation failed");
    }

    std::size_t count = 1;
    for (const std::int64_t dimension : dimensions) {
        if (dimension < 0) {
            return Status::error(StatusCode::invalid_argument,
                                 "tensor dimensions must be non-negative");
        }
        const auto value = static_cast<std::uint64_t>(dimension);
        if (value != 0 &&
            count > std::numeric_limits<std::size_t>::max() / value) {
            return Status::error(StatusCode::invalid_argument,
                                 "tensor element count overflows size_t");
        }
        count *= static_cast<std::size_t>(value);
    }

    std::uint64_t stride = 1;
    for (std::size_t i = dimensions.size(); i > 0; --i) {
        if (stride > static_cast<std::uint64_t>(
                         std::numeric_limits<std::int64_t>::max())) {
            return Status::error(StatusCode::invalid_argument,
                                 "tensor stride overflows int64");
        }
        descriptor.strides[i - 1] = static_cast<std::int64_t>(stride);
        const auto dimension = static_cast<std::uint64_t>(dimensions[i - 1]);
        if (dimension != 0 &&
            stride > static_cast<std::uint64_t>(
                         std::numeric_limits<std::int64_t>::max()) / dimension) {
            return Status::error(StatusCode::invalid_argument,
                                 "tensor stride overflows int64");
        }
        stride *= dimension;
    }

    descriptor.element_count = count;
    *output = std::move(descriptor);
    return Status::ok();
}

Tensor::Tensor(TensorDescriptor descriptor, std::vector<float> values)
    : descriptor_(std::move(descriptor)),
      values_(std::move(values)),
      valid_(true) {}

Status Tensor::create(const std::vector<std::int64_t>& shape,
                      std::vector<float> values,
                      Tensor* output) {
    if (output == nullptr) {
        return Status::error(StatusCode::invalid_argument,
                             "tensor output must not be null");
    }

    TensorDescriptor descriptor;
    const Status descriptor_status = TensorDescriptor::contiguous(shape, &descriptor);
    if (!descriptor_status.is_ok()) {
        return descriptor_status;
    }
    if (values.size() != descriptor.element_count) {
        return Status::error(StatusCode::invalid_argument,
                             "tensor data length does not match its shape");
    }

    *output = Tensor(std::move(descriptor), std::move(values));
    return Status::ok();
}

const TensorDescriptor& Tensor::descriptor() const noexcept {
    return descriptor_;
}

const std::vector<float>& Tensor::values() const noexcept {
    return values_;
}

std::vector<float>& Tensor::values() noexcept {
    return values_;
}

bool Tensor::valid() const noexcept {
    return valid_;
}

} // namespace gcore::linear
