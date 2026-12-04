#pragma once

#include "gcore/backend.hpp"
#include "gcore/status.hpp"

namespace gcore {

// Runtime borrows the backend pointer: the backend must outlive the Runtime.
// Passing nullptr creates a host-only runtime with no device backend attached.
class Runtime {
public:
    explicit Runtime(Backend* backend = nullptr) noexcept;
    ~Runtime();

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    Runtime(Runtime&&) = delete;
    Runtime& operator=(Runtime&&) = delete;

    Status initialize();
    Status shutdown();

    [[nodiscard]] bool is_initialized() const noexcept;
    [[nodiscard]] Backend* backend() const noexcept;

private:
    Backend* backend_{nullptr};
    bool initialized_{false};
};

} // namespace gcore
