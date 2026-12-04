#include "gcore/linear/ops.hpp"

#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gcore::linear {
namespace {

Status validate_output(Tensor* output) {
    if (output == nullptr) {
        return Status::error(StatusCode::invalid_argument,
                             "operator output must not be null");
    }
    return Status::ok();
}

} // namespace

Status matmul(const Tensor& lhs, const Tensor& rhs, Tensor* output) {
    const Status output_status = validate_output(output);
    if (!output_status.is_ok()) return output_status;
    if (!lhs.valid() || !rhs.valid()) {
        return Status::error(StatusCode::invalid_argument,
                             "matmul inputs must be valid tensors");
    }

    const auto& a = lhs.descriptor().shape;
    const auto& b = rhs.descriptor().shape;
    if (a.size() != 2 || b.size() != 2 || a[1] != b[0]) {
        return Status::error(StatusCode::invalid_argument,
                             "matmul requires rank-2 tensors with matching inner dimensions");
    }

    const std::size_t rows = static_cast<std::size_t>(a[0]);
    const std::size_t inner = static_cast<std::size_t>(a[1]);
    const std::size_t columns = static_cast<std::size_t>(b[1]);
    TensorDescriptor output_descriptor;
    const Status shape_status = TensorDescriptor::contiguous({a[0], b[1]}, &output_descriptor);
    if (!shape_status.is_ok()) return shape_status;
    const std::size_t result_count = output_descriptor.element_count;

    std::vector<float> result;
    try {
        result.assign(result_count, 0.0F);
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::invalid_state,
                             "matmul output allocation failed");
    } catch (const std::length_error&) {
        return Status::error(StatusCode::invalid_state,
                             "matmul output exceeds the maximum vector size");
    }

    const auto& av = lhs.values();
    const auto& bv = rhs.values();
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t k = 0; k < inner; ++k) {
            const float left = av[row * inner + k];
            for (std::size_t column = 0; column < columns; ++column) {
                result[row * columns + column] +=
                    left * bv[k * columns + column];
            }
        }
    }

    return Tensor::create({a[0], b[1]}, std::move(result), output);
}

Status add(const Tensor& lhs, const Tensor& rhs, Tensor* output) {
    const Status output_status = validate_output(output);
    if (!output_status.is_ok()) return output_status;
    if (!lhs.valid() || !rhs.valid() ||
        lhs.descriptor().shape != rhs.descriptor().shape) {
        return Status::error(StatusCode::invalid_argument,
                             "add requires valid tensors with identical shapes");
    }

    std::vector<float> result;
    try {
        result.resize(lhs.values().size());
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::invalid_state,
                             "add output allocation failed");
    }

    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = lhs.values()[i] + rhs.values()[i];
    }
    return Tensor::create(lhs.descriptor().shape, std::move(result), output);
}

Status relu(const Tensor& input, Tensor* output) {
    const Status output_status = validate_output(output);
    if (!output_status.is_ok()) return output_status;
    if (!input.valid()) {
        return Status::error(StatusCode::invalid_argument,
                             "relu input must be a valid tensor");
    }

    std::vector<float> result;
    try {
        result.resize(input.values().size());
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::invalid_state,
                             "relu output allocation failed");
    }

    for (std::size_t i = 0; i < result.size(); ++i) {
        const float value = input.values()[i];
        result[i] = value > 0.0F ? value : 0.0F;
    }
    return Tensor::create(input.descriptor().shape, std::move(result), output);
}

} // namespace gcore::linear
