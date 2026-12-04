#pragma once

#include "gcore/linear/tensor.hpp"

namespace gcore::linear {

// CPU reference implementations. Inputs are contiguous float32 tensors.
[[nodiscard]] Status matmul(const Tensor& lhs, const Tensor& rhs, Tensor* output);
[[nodiscard]] Status add(const Tensor& lhs, const Tensor& rhs, Tensor* output);
[[nodiscard]] Status relu(const Tensor& input, Tensor* output);

} // namespace gcore::linear
