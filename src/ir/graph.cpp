#include "gcore/ir/graph.hpp"
#include <utility>

namespace gcore::ir {
bool Graph::valid_type(const ValueType& type) noexcept {
    for (const std::int64_t dimension : type.shape) {
        if (dimension < 0) return false;
    }
    if (type.kind == ValueKind::scalar && !type.shape.empty()) return false;
    return true;
}

Status Graph::add_input(ValueType type, ValueId* output) {
    if (output == nullptr)
        return Status::error(StatusCode::invalid_argument, "add_input requires a non-null output pointer");
    if (!valid_type(type))
        return Status::error(StatusCode::invalid_argument, "input has an invalid value type or shape");
    if (next_value_ == 0)
        return Status::error(StatusCode::graph_error, "value identifier space exhausted");
    const ValueId id = next_value_++;
    values_.emplace(id, std::move(type));
    *output = id;
    return Status::ok();
}

Status Graph::add_operation(EngineKind engine, std::string opcode,
                            std::vector<ValueId> inputs, ValueType output_type,
                            ValueId* output) {
    if (output == nullptr)
        return Status::error(StatusCode::invalid_argument, "add_operation requires a non-null output pointer");
    if (opcode.empty())
        return Status::error(StatusCode::invalid_argument, "operation opcode must not be empty");
    if (!valid_type(output_type))
        return Status::error(StatusCode::invalid_argument, "operation output has an invalid value type or shape");
    for (const ValueId input : inputs) {
        if (!contains(input))
            return Status::error(StatusCode::graph_error, "operation references an unknown or forward value");
    }
    if (next_value_ == 0)
        return Status::error(StatusCode::graph_error, "value identifier space exhausted");
    const ValueId id = next_value_++;
    values_.emplace(id, output_type);
    operations_.push_back(Operation{id, engine, std::move(opcode), std::move(inputs), std::move(output_type)});
    *output = id;
    return Status::ok();
}

Status Graph::validate() const noexcept {
    if (values_.size() != static_cast<std::size_t>(next_value_ - 1))
        return Status::error(StatusCode::graph_error, "value identifier sequence is inconsistent");
    for (const Operation& operation : operations_) {
        if (operation.opcode.empty() || !contains(operation.output) || !valid_type(operation.output_type))
            return Status::error(StatusCode::graph_error, "operation contains invalid metadata");
        for (const ValueId input : operation.inputs) {
            if (!contains(input) || input >= operation.output)
                return Status::error(StatusCode::graph_error, "operation dependency is invalid or not topological");
        }
    }
    return Status::ok();
}

const std::vector<Operation>& Graph::operations() const noexcept { return operations_; }
bool Graph::contains(ValueId value) const noexcept { return values_.find(value) != values_.end(); }
const ValueType* Graph::type_of(ValueId value) const noexcept {
    const auto found = values_.find(value);
    return found == values_.end() ? nullptr : &found->second;
}
std::size_t Graph::value_count() const noexcept { return values_.size(); }
} // namespace gcore::ir
