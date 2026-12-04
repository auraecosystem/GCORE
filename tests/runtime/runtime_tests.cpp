#include <cstdlib>
#include <iostream>
#include <string_view>

#include "gcore/runtime.hpp"

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

class FakeBackend final : public gcore::Backend {
public:
    explicit FakeBackend(bool fail_initialize = false,
                         bool fail_shutdown = false) noexcept
        : fail_initialize_(fail_initialize),
          fail_shutdown_(fail_shutdown) {}

    [[nodiscard]] std::string_view name() const noexcept override {
        return "fake";
    }

    gcore::Status initialize() override {
        ++initialize_calls;
        if (fail_initialize_) {
            return gcore::Status::error(
                gcore::StatusCode::backend_error, "intentional init failure");
        }
        return gcore::Status::ok();
    }

    gcore::Status shutdown() override {
        ++shutdown_calls;
        if (fail_shutdown_) {
            return gcore::Status::error(
                gcore::StatusCode::backend_error, "intentional shutdown failure");
        }
        return gcore::Status::ok();
    }

    int initialize_calls{0};
    int shutdown_calls{0};

private:
    bool fail_initialize_;
    bool fail_shutdown_;
};

void test_host_only_runtime() {
    gcore::Runtime runtime;
    expect(runtime.initialize().is_ok(), "host-only initialize succeeds");
    expect(runtime.is_initialized(), "host-only runtime enters initialized state");
    expect(runtime.shutdown().is_ok(), "host-only shutdown succeeds");
    expect(!runtime.is_initialized(), "host-only runtime leaves initialized state");
}

void test_backend_lifecycle() {
    FakeBackend backend;
    gcore::Runtime runtime(&backend);

    expect(runtime.backend() == &backend, "runtime retains borrowed backend pointer");
    expect(runtime.initialize().is_ok(), "backend initialize succeeds");
    expect(runtime.initialize().is_ok(), "repeated initialize is idempotent");
    expect(backend.initialize_calls == 1, "backend initialized exactly once");
    expect(runtime.shutdown().is_ok(), "backend shutdown succeeds");
    expect(runtime.shutdown().is_ok(), "repeated shutdown is idempotent");
    expect(backend.shutdown_calls == 1, "backend shut down exactly once");
}

void test_initialize_failure() {
    FakeBackend backend(true, false);
    gcore::Runtime runtime(&backend);

    const gcore::Status status = runtime.initialize();
    expect(!status.is_ok(), "backend initialization failure is propagated");
    expect(status.code() == gcore::StatusCode::backend_error,
           "backend error code is preserved");
    expect(!runtime.is_initialized(),
           "runtime remains uninitialized after backend init failure");
    expect(backend.shutdown_calls == 0,
           "shutdown is not called after failed initialization");
}

void test_shutdown_failure() {
    FakeBackend backend(false, true);
    gcore::Runtime runtime(&backend);

    expect(runtime.initialize().is_ok(), "runtime initializes before shutdown failure");
    const gcore::Status status = runtime.shutdown();
    expect(!status.is_ok(), "backend shutdown failure is propagated");
    expect(runtime.is_initialized(),
           "runtime remains initialized when backend shutdown fails");
}

} // namespace

int main() {
    test_host_only_runtime();
    test_backend_lifecycle();
    test_initialize_failure();
    test_shutdown_failure();

    if (failures != 0) {
        std::cerr << failures << " test assertion(s) failed\n";
        return EXIT_FAILURE;
    }

    std::cout << "All GCORE runtime tests passed.\n";
    return EXIT_SUCCESS;
}
