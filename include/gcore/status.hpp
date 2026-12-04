#pragma once

#include <string>
#include <utility>

namespace gcore {

enum class StatusCode {
    success = 0,
    invalid_state,
    backend_error,
    not_supported,
    invalid_argument,
    graph_error
};

class Status {
public:
    Status() = default;

    static Status ok() {
        return Status(StatusCode::success, {});
    }

    static Status error(StatusCode code, std::string message) {
        return Status(code, std::move(message));
    }

    [[nodiscard]] bool is_ok() const noexcept {
        return code_ == StatusCode::success;
    }

    [[nodiscard]] StatusCode code() const noexcept {
        return code_;
    }

    [[nodiscard]] const std::string& message() const noexcept {
        return message_;
    }

private:
    Status(StatusCode code, std::string message)
        : code_(code), message_(std::move(message)) {}

    StatusCode code_{StatusCode::success};
    std::string message_;
};

} // namespace gcore
