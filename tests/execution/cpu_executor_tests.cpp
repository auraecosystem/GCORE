#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>
#include "gcore/execution/cpu_executor.hpp"

namespace {
int failures = 0;
void expect(bool condition, const char* message) {
    if (!condition) { std::cerr << "FAIL: " << message << '\n'; ++failures; }
}
gcore::ir::ValueType tensor_type(std::vector<std::int64_t> shape) {
    return {gcore::ir::ValueKind::tensor, gcore::ir::ScalarType::float32, std::move(shape)};
}
gcore::linear::Tensor make_tensor(std::vector<std::int64_t> shape, std::vector<float> values) {
    gcore::linear::Tensor tensor;
    expect(gcore::linear::Tensor::create(shape, std::move(values), &tensor).is_ok(),
           "test tensor creation succeeds");
    return tensor;
}
void test_linear_graph_execution() {
    using namespace gcore;
    ir::Graph graph;
    ir::ValueId lhs = 0, rhs = 0, product = 0, sum = 0, activated = 0;
    expect(graph.add_input(tensor_type({2, 2}), &lhs).is_ok(), "register left input");
    expect(graph.add_input(tensor_type({2, 2}), &rhs).is_ok(), "register right input");
    expect(graph.add_operation(ir::EngineKind::linear, "matmul", {lhs, rhs},
                               tensor_type({2, 2}), &product).is_ok(), "append matmul");
    expect(graph.add_operation(ir::EngineKind::linear, "add", {product, lhs},
                               tensor_type({2, 2}), &sum).is_ok(), "append add");
    expect(graph.add_operation(ir::EngineKind::linear, "relu", {sum},
                               tensor_type({2, 2}), &activated).is_ok(), "append relu");

    execution::TensorBindings inputs;
    inputs.emplace(lhs, make_tensor({2, 2}, {1, 2, 3, 4}));
    inputs.emplace(rhs, make_tensor({2, 2}, {5, 6, 7, 8}));
    execution::TensorBindings outputs;
    const Status status = execution::CpuExecutor{}.execute(graph, inputs, &outputs);
    expect(status.is_ok(), "CPU executor runs the linear graph");
    expect(outputs.size() == 5, "executor returns inputs and intermediate values");
    const auto result = outputs.find(activated);
    expect(result != outputs.end(), "final graph value is materialized");
    if (result != outputs.end())
        expect(result->second.values() == std::vector<float>({20, 24, 46, 54}),
               "matmul, add, and relu produce expected values");
}
void test_failure_paths() {
    using namespace gcore;
    ir::Graph graph;
    ir::ValueId input = 0, output = 0;
    expect(graph.add_input(tensor_type({2}), &input).is_ok(), "register failure input");
    expect(graph.add_operation(ir::EngineKind::linear, "relu", {input},
                               tensor_type({2}), &output).is_ok(), "append failure relu");
    execution::TensorBindings outputs;
    outputs.emplace(77, make_tensor({1}, {77}));
    execution::TensorBindings missing;
    expect(!execution::CpuExecutor{}.execute(graph, missing, &outputs).is_ok(),
           "missing input is rejected");
    expect(outputs.size() == 1 && outputs.find(77) != outputs.end(),
           "failed execution leaves caller output unchanged");
    execution::TensorBindings wrong_shape;
    wrong_shape.emplace(input, make_tensor({1}, {1}));
    expect(!execution::CpuExecutor{}.execute(graph, wrong_shape, &outputs).is_ok(),
           "input shape mismatch is rejected");
    expect(!execution::CpuExecutor{}.execute(graph, missing, nullptr).is_ok(),
           "null output map is rejected");
}
void test_unsupported_engine() {
    using namespace gcore;
    ir::Graph graph;
    ir::ValueId input = 0, output = 0;
    expect(graph.add_input(tensor_type({1}), &input).is_ok(), "register neural input");
    expect(graph.add_operation(ir::EngineKind::neural, "dense", {input},
                               tensor_type({1}), &output).is_ok(), "append neural op");
    execution::TensorBindings inputs;
    inputs.emplace(input, make_tensor({1}, {2}));
    execution::TensorBindings outputs;
    const Status status = execution::CpuExecutor{}.execute(graph, inputs, &outputs);
    expect(status.code() == StatusCode::not_supported, "unsupported engine returns not_supported");
}
}
int main() {
    test_linear_graph_execution();
    test_failure_paths();
    test_unsupported_engine();
    if (failures != 0) {
        std::cerr << failures << " assertion(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "All GCORE CPU executor tests passed.\n";
    return EXIT_SUCCESS;
}
