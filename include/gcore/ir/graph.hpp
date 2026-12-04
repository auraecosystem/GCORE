#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include "gcore/status.hpp"

namespace gcore::ir {
using ValueId = std::uint32_t;
enum class EngineKind { linear, neural, symbolic, general };
enum class ValueKind { scalar, tensor, symbolic_expression };
enum class ScalarType { boolean, int32, int64, float16, bfloat16, float32, float64 };

struct ValueType {
    ValueKind kind{ValueKind::tensor};
    ScalarType element_type{ScalarType::float32};
    // Empty shape represents a scalar; dimensions must be non-negative.
    std::vector<std::int64_t> shape;
};

struct Operation {
    ValueId output{0};
    EngineKind engine{EngineKind::general};
    std::string opcode;
    std::vector<ValueId> inputs;
    ValueType output_type;
};

// Typed, append-only graph shared by all GCORE engines.
class Graph {
public:
    Status add_input(ValueType type, ValueId* output);
    Status add_operation(EngineKind engine, std::string opcode,
                         std::vector<ValueId> inputs, ValueType output_type,
                         ValueId* output);
    [[nodiscard]] Status validate() const;
    [[nodiscard]] const std::vector<Operation>& operations() const noexcept;
    [[nodiscard]] bool contains(ValueId value) const noexcept;
    [[nodiscard]] const ValueType* type_of(ValueId value) const noexcept;
    [[nodiscard]] std::size_t value_count() const noexcept;
private:
    static bool valid_type(const ValueType& type) noexcept;
    ValueId next_value_{1};
    std::unordered_map<ValueId, ValueType> values_;
    std::vector<Operation> operations_;
};
} // namespace gcore::ir
