#include "gcore/execution/cpu_executor.hpp"
#include <new>
#include <unordered_set>
#include <utility>
#include "gcore/linear/ops.hpp"

namespace gcore::execution {
namespace {
Status fail(StatusCode code, const char* message) {
    return Status::error(code, message);
}
bool is_float32_tensor(const ir::ValueType& type) {
    return type.kind == ir::ValueKind::tensor &&
           type.element_type == ir::ScalarType::float32;
}
Status validate_binding(const ir::ValueType& type, const linear::Tensor& tensor) {
    if (!is_float32_tensor(type) || !tensor.valid())
        return fail(StatusCode::invalid_argument, "CPU linear execution requires valid float32 tensors");
    if (type.shape != tensor.descriptor().shape)
        return fail(StatusCode::invalid_argument, "bound tensor shape does not match its GCORE-IR value type");
    return Status::ok();
}
} // namespace

Status CpuExecutor::execute(const ir::Graph& graph, const TensorBindings& inputs,
                            TensorBindings* outputs) const {
    if (outputs == nullptr)
        return fail(StatusCode::invalid_argument, "CPU executor output map must not be null");

    const Status graph_status = graph.validate();
    if (!graph_status.is_ok()) return graph_status;

    std::unordered_set<ir::ValueId> operation_outputs;
    for (const ir::Operation& operation : graph.operations())
        operation_outputs.insert(operation.output);

    std::size_t input_count = 0;
    for (std::size_t raw_id = 1; raw_id <= graph.value_count(); ++raw_id) {
        const auto id = static_cast<ir::ValueId>(raw_id);
        if (operation_outputs.find(id) != operation_outputs.end()) continue;
        ++input_count;
        const auto binding = inputs.find(id);
        if (binding == inputs.end())
            return fail(StatusCode::invalid_argument, "a required GCORE-IR input tensor was not supplied");
        const ir::ValueType* type = graph.type_of(id);
        if (type == nullptr)
            return fail(StatusCode::graph_error, "graph input has no registered value type");
        const Status status = validate_binding(*type, binding->second);
        if (!status.is_ok()) return status;
    }
    if (inputs.size() != input_count)
        return fail(StatusCode::invalid_argument, "input map contains an unknown or non-input value identifier");

    try {
        TensorBindings computed = inputs;
        for (const ir::Operation& operation : graph.operations()) {
            if (operation.engine != ir::EngineKind::linear)
                return fail(StatusCode::not_supported, "CPU executor currently supports only the linear engine");
            if (!is_float32_tensor(operation.output_type))
                return fail(StatusCode::not_supported, "CPU linear executor supports float32 tensor outputs only");

            linear::Tensor result;
            Status status;
            if (operation.opcode == "matmul" || operation.opcode == "add") {
                if (operation.inputs.size() != 2)
                    return fail(StatusCode::graph_error, "binary linear IR operation requires exactly two inputs");
                const auto lhs = computed.find(operation.inputs[0]);
                const auto rhs = computed.find(operation.inputs[1]);
                if (lhs == computed.end() || rhs == computed.end())
                    return fail(StatusCode::graph_error, "linear operation references an unavailable value");
                status = operation.opcode == "matmul"
                    ? linear::matmul(lhs->second, rhs->second, &result)
                    : linear::add(lhs->second, rhs->second, &result);
            } else if (operation.opcode == "relu") {
                if (operation.inputs.size() != 1)
                    return fail(StatusCode::graph_error, "relu IR operation requires exactly one input");
                const auto input = computed.find(operation.inputs[0]);
                if (input == computed.end())
                    return fail(StatusCode::graph_error, "relu references an unavailable value");
                status = linear::relu(input->second, &result);
            } else {
                return fail(StatusCode::not_supported, "CPU executor does not recognize this linear opcode");
            }

            if (!status.is_ok()) return status;
            if (result.descriptor().shape != operation.output_type.shape)
                return fail(StatusCode::graph_error, "computed tensor shape does not match the IR output type");
            computed.emplace(operation.output, std::move(result));
        }
        *outputs = std::move(computed);
    } catch (const std::bad_alloc&) {
        return fail(StatusCode::invalid_state, "CPU executor could not allocate its value bindings");
    }
    return Status::ok();
}
} // namespace gcore::execution
