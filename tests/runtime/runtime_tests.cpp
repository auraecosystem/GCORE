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
        : fail_initialize_(fail_initialize), fail_shutdown_(fail_shutdown) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "fake"; }

    gcore::Status initialize() override {
        ++initialize_calls;
        return fail_initialize_
            ? gcore::Status::error(gcore::StatusCode::backend_error, "init failure")
            : gcore::Status::ok();
    }

    gcore::Status shutdown() override {
        ++shutdown_calls;
        return fail_shutdown_
            ? gcore::Status::error(gcore::StatusCode::backend_error, "shutdown failure")
            : gcore::Status::ok();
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
    expect(runtime.is_initialized(), "runtime becomes initialized");
    expect(runtime.shutdown().is_ok(), "host-only shutdown succeeds");
    expect(!runtime.is_initialized(), "runtime becomes uninitialized");
}

void test_backend_lifecycle() {
    FakeBackend backend;
    gcore::Runtime runtime(&backend);
    expect(runtime.initialize().is_ok(), "backend initializes");
    expect(runtime.initialize().is_ok(), "initialize is idempotent");
    expect(backend.initialize_calls == 1, "backend initializes once");
    expect(runtime.shutdown().is_ok(), "backend shuts down");
    expect(runtime.shutdown().is_ok(), "shutdown is idempotent");
    expect(backend.shutdown_calls == 1, "backend shuts down once");
}

void test_initialize_failure() {
    FakeBackend backend(true, false);
    gcore::Runtime runtime(&backend);
    const auto status = runtime.initialize();
    expect(!status.is_ok(), "initialize failure propagates");
    expect(status.code() == gcore::StatusCode::backend_error, "error code preserved");
    expect(!runtime.is_initialized(), "failed initialization leaves runtime stopped");
}

void test_shutdown_failure() {
    FakeBackend backend(false, true);
    gcore::Runtime runtime(&backend);
    expect(runtime.initialize().is_ok(), "runtime initializes before shutdown failure");
    const auto status = runtime.shutdown();
    expect(!status.is_ok(), "shutdown failure propagates");
    expect(runtime.is_initialized(), "failed shutdown preserves initialized state");
}

} // namespace

int main() {
    test_host_only_runtime();
    test_backend_lifecycle();
    test_initialize_failure();
    test_shutdown_failure();

    if (failures != 0) {
        std::cerr << failures << " assertion(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "All GCORE runtime tests passed.\n";
    return EXIT_SUCCESS;
}
