#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gcore/status.hpp"

namespace gcore::linear {

struct TensorDescriptor {
    std::vector<std::int64_t> shape;
    std::vector<std::int64_t> strides;
    std::size_t element_count{0};

    [[nodiscard]] static Status contiguous(
        const std::vector<std::int64_t>& shape,
        TensorDescriptor* output);
};

class Tensor {
public:
    Tensor() = default;

    [[nodiscard]] static Status create(
        const std::vector<std::int64_t>& shape,
        std::vector<float> values,
        Tensor* output);

    [[nodiscard]] const TensorDescriptor& descriptor() const noexcept;
    [[nodiscard]] const std::vector<float>& values() const noexcept;
    [[nodiscard]] std::vector<float>& values() noexcept;
    [[nodiscard]] bool valid() const noexcept;

private:
    Tensor(TensorDescriptor descriptor, std::vector<float> values);

    TensorDescriptor descriptor_;
    std::vector<float> values_;
    bool valid_{false};
};

} // namespace gcore::linear
