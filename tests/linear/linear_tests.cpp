#include <cmath>
#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>

#include "gcore/linear/ops.hpp"

namespace {
int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

bool close(float actual, float expected) {
    return std::fabs(actual - expected) <= 1.0e-5F;
}

gcore::linear::Tensor make_tensor(std::vector<std::int64_t> shape,
                                  std::vector<float> values) {
    gcore::linear::Tensor tensor;
    const auto status = gcore::linear::Tensor::create(shape, std::move(values), &tensor);
    if (!status.is_ok()) {
        std::cerr << "test tensor construction failed: " << status.message() << '\n';
        ++failures;
    }
    return tensor;
}

void test_descriptor() {
    using gcore::linear::TensorDescriptor;
    TensorDescriptor descriptor;
    expect(TensorDescriptor::contiguous({2, 3, 4}, &descriptor).is_ok(),
           "create contiguous descriptor");
    expect(descriptor.element_count == 24, "descriptor element count");
    expect(descriptor.strides == std::vector<std::int64_t>({12, 4, 1}),
           "row-major contiguous strides");
    expect(!TensorDescriptor::contiguous({2, -1}, &descriptor).is_ok(),
           "negative dimension rejected");
    expect(!TensorDescriptor::contiguous({1}, nullptr).is_ok(),
           "null descriptor output rejected");
}

void test_matmul() {
    using namespace gcore::linear;
    const Tensor a = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor b = make_tensor({3, 2}, {7, 8, 9, 10, 11, 12});
    Tensor output;
    expect(matmul(a, b, &output).is_ok(), "matrix multiplication succeeds");
    expect(output.descriptor().shape == std::vector<std::int64_t>({2, 2}),
           "matmul output shape");
    const std::vector<float> expected{58, 64, 139, 154};
    expect(output.values().size() == expected.size(), "matmul output size");
    for (std::size_t i = 0; i < expected.size(); ++i)
        expect(close(output.values()[i], expected[i]), "matmul numerical result");

    Tensor invalid;
    expect(!matmul(a, a, &invalid).is_ok(), "incompatible matmul dimensions rejected");
    expect(!matmul(a, b, nullptr).is_ok(), "null matmul output rejected");
}

void test_add_and_relu() {
    using namespace gcore::linear;
    const Tensor a = make_tensor({2, 2}, {-2, 1, 3, -4});
    const Tensor b = make_tensor({2, 2}, {1, 2, 3, 4});
    Tensor sum;
    expect(add(a, b, &sum).is_ok(), "elementwise addition succeeds");
    const std::vector<float> expected_sum{-1, 3, 6, 0};
    for (std::size_t i = 0; i < expected_sum.size(); ++i)
        expect(close(sum.values()[i], expected_sum[i]), "addition numerical result");

    Tensor activated;
    expect(relu(sum, &activated).is_ok(), "relu succeeds");
    const std::vector<float> expected_relu{0, 3, 6, 0};
    for (std::size_t i = 0; i < expected_relu.size(); ++i)
        expect(close(activated.values()[i], expected_relu[i]), "relu numerical result");

    Tensor mismatch = make_tensor({4}, {1, 2, 3, 4});
    Tensor unused;
    expect(!add(a, mismatch, &unused).is_ok(), "mismatched add shapes rejected");
}

void test_tensor_creation() {
    using namespace gcore::linear;
    Tensor tensor;
    expect(!Tensor::create({2, 2}, {1, 2, 3}, &tensor).is_ok(),
           "tensor data length mismatch rejected");
    expect(!Tensor::create({2}, {1, 2}, nullptr).is_ok(),
           "null tensor output rejected");
    expect(!tensor.valid(), "failed tensor construction leaves output invalid");
}

} // namespace

int main() {
    test_descriptor();
    test_matmul();
    test_add_and_relu();
    test_tensor_creation();
    if (failures != 0) {
        std::cerr << failures << " assertion(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "All GCORE linear tests passed.\n";
    return EXIT_SUCCESS;
}
