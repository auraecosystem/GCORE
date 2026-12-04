#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <utility>
#include "gcore/memory/memory_resource.hpp"
namespace {
int failures = 0;
void expect(bool condition, const char* message) {
    if (!condition) { std::cerr << "FAIL: " << message << '\n'; ++failures; }
}
void test_aligned_host_buffer() {
    auto resource = std::make_shared<gcore::memory::HostMemoryResource>();
    gcore::memory::Buffer buffer;
    const auto status = gcore::memory::Buffer::create(resource, 256U, 64U, &buffer);
    expect(status.is_ok(), "aligned host buffer allocation succeeds");
    expect(buffer.valid(), "allocated buffer is valid");
    expect(buffer.size() == 256U, "buffer records its byte size");
    expect(buffer.alignment() == 64U, "buffer records its alignment");
    if (buffer.valid())
        expect(reinterpret_cast<std::uintptr_t>(buffer.data()) % 64U == 0U,
               "buffer address satisfies requested alignment");
}
void test_move_ownership() {
    auto resource = std::make_shared<gcore::memory::HostMemoryResource>();
    gcore::memory::Buffer first;
    expect(gcore::memory::Buffer::create(resource, 128U, 64U, &first).is_ok(),
           "source buffer allocation succeeds");
    void* original = first.data();
    gcore::memory::Buffer second(std::move(first));
    expect(!first.valid(), "move construction empties source");
    expect(second.valid() && second.data() == original, "move construction transfers allocation");
    gcore::memory::Buffer third;
    third = std::move(second);
    expect(!second.valid(), "move assignment empties source");
    expect(third.valid() && third.data() == original, "move assignment transfers allocation");
    third.reset();
    expect(!third.valid() && third.size() == 0U, "reset releases and clears allocation");
}
void test_invalid_requests_preserve_output() {
    auto resource = std::make_shared<gcore::memory::HostMemoryResource>();
    gcore::memory::Buffer output;
    expect(gcore::memory::Buffer::create(resource, 32U, 16U, &output).is_ok(),
           "initial output allocation succeeds");
    void* original = output.data();
    expect(!gcore::memory::Buffer::create(resource, 0U, 64U, &output).is_ok(),
           "zero-byte buffer is rejected");
    expect(output.data() == original, "failed creation preserves output");
    expect(!gcore::memory::Buffer::create(resource, 32U, 24U, &output).is_ok(),
           "non-power-of-two alignment is rejected");
    expect(output.data() == original, "invalid alignment preserves output");
    expect(!gcore::memory::Buffer::create(resource, 32U, 64U, nullptr).is_ok(),
           "null output is rejected");
    expect(!gcore::memory::Buffer::create(nullptr, 32U, 64U, &output).is_ok(),
           "null resource is rejected");
}
}
int main() {
    test_aligned_host_buffer();
    test_move_ownership();
    test_invalid_requests_preserve_output();
    if (failures != 0) { std::cerr << failures << " assertion(s) failed\n"; return EXIT_FAILURE; }
    std::cout << "All GCORE memory resource tests passed.\n";
    return EXIT_SUCCESS;
}
