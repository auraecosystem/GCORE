#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>
#include "gcore/ir/graph.hpp"

namespace {
int failures = 0;
void expect(bool condition, const char* message) {
    if (!condition) { std::cerr << "FAIL: " << message << '\n'; ++failures; }
}
gcore::ir::ValueType tensor(std::vector<std::int64_t> shape) {
    return {gcore::ir::ValueKind::tensor, gcore::ir::ScalarType::float32, std::move(shape)};
}
void test_cross_engine_graph() {
    using namespace gcore::ir;
    Graph graph;
    ValueId input = 0, linear = 0, neural = 0, symbolic = 0;
    expect(graph.add_input(tensor({2, 4}), &input).is_ok(), "register tensor input");
    expect(graph.add_operation(EngineKind::linear, "matmul", {input}, tensor({2, 8}), &linear).is_ok(), "append linear operation");
    expect(graph.add_operation(EngineKind::neural, "gelu", {linear}, tensor({2, 8}), &neural).is_ok(), "append neural operation");
    expect(graph.add_operation(EngineKind::symbolic, "shape_assert", {neural},
        {ValueKind::symbolic_expression, ScalarType::boolean, {}}, &symbolic).is_ok(), "append symbolic operation");
    expect(graph.add_operation(EngineKind::general, "custom_kernel", {symbolic},
        tensor({2, 8}), &input).is_ok(), "append general operation");
    expect(graph.validate().is_ok(), "cross-engine graph validates");
    expect(graph.operations().size() == 4, "graph retains all operations");
    expect(graph.value_count() == 5, "graph tracks input and output values");
    expect(graph.type_of(neural) != nullptr, "value type is queryable");
    expect(graph.type_of(9999) == nullptr, "unknown value has no type");
}
void test_invalid_graph_inputs() {
    using namespace gcore::ir;
    Graph graph;
    ValueId output = 0;
    expect(!graph.add_input(tensor({2, -1}), &output).is_ok(), "negative dimension rejected");
    expect(!graph.add_input(tensor({2, 2}), nullptr).is_ok(), "null output pointer rejected");
    expect(!graph.add_operation(EngineKind::general, "", {}, tensor({1}), &output).is_ok(), "empty opcode rejected");
    expect(!graph.add_operation(EngineKind::linear, "matmul", {42}, tensor({1}), &output).is_ok(), "unknown dependency rejected");
    expect(graph.add_input(tensor({2, 2}), &output).is_ok(), "valid input remains addable");
    expect(graph.validate().is_ok(), "graph remains valid after rejected operations");
}
}
int main() {
    test_cross_engine_graph();
    test_invalid_graph_inputs();
    if (failures != 0) { std::cerr << failures << " assertion(s) failed\n"; return EXIT_FAILURE; }
    std::cout << "All GCORE IR tests passed.\n";
    return EXIT_SUCCESS;
}
