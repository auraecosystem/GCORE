#pragma once
#include "gcore/execution/executor.hpp"
namespace gcore::execution {
class CpuExecutor final : public Executor {
public:
    [[nodiscard]] Status execute(const ir::Graph& graph,
                                 const TensorBindings& inputs,
                                 TensorBindings* outputs) const override;
};
} // namespace gcore::execution
