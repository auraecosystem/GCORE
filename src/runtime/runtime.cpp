#include "gcore/runtime.hpp"

namespace gcore {

Runtime::Runtime(Backend* backend) noexcept
    : backend_(backend) {}

Runtime::~Runtime() {
    if (initialized_) {
        (void)shutdown();
    }
}

Status Runtime::initialize() {
    if (initialized_) {
        return Status::ok();
    }

    if (backend_ != nullptr) {
        const Status status = backend_->initialize();
        if (!status.is_ok()) {
            return status;
        }
    }

    initialized_ = true;
    return Status::ok();
}

Status Runtime::shutdown() {
    if (!initialized_) {
        return Status::ok();
    }

    if (backend_ != nullptr) {
        const Status status = backend_->shutdown();
        if (!status.is_ok()) {
            return status;
        }
    }

    initialized_ = false;
    return Status::ok();
}

bool Runtime::is_initialized() const noexcept {
    return initialized_;
}

Backend* Runtime::backend() const noexcept {
    return backend_;
}

} // namespace gcore
