#pragma once
#include <unordered_map>
#include "gcore/ir/graph.hpp"
#include "gcore/linear/tensor.hpp"
namespace gcore::execution {
using TensorBindings = std::unordered_map<ir::ValueId, linear::Tensor>;
// Backend-neutral contract for executing a validated GCORE-IR graph.
class Executor {
public:
    virtual ~Executor() = default;
    [[nodiscard]] virtual Status execute(const ir::Graph& graph,
                                         const TensorBindings& inputs,
                                         TensorBindings* outputs) const = 0;
};
} // namespace gcore::execution
