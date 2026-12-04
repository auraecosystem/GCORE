#pragma once
#include <unordered_map>
#include "gcore/ir/graph.hpp"
#include "gcore/linear/tensor.hpp"

namespace gcore::execution {
using TensorBindings = std::unordered_map<ir::ValueId, linear::Tensor>;

// Executes the supported linear subset of GCORE-IR using the CPU reference engine.
// The output map contains graph inputs and every successfully computed value.
class CpuExecutor {
public:
    [[nodiscard]] Status execute(const ir::Graph& graph,
                                 const TensorBindings& inputs,
                                 TensorBindings* outputs) const;
};
} // namespace gcore::execution
