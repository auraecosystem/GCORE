#pragma once

#include <string_view>

#include "gcore/status.hpp"

namespace gcore {

// Backend implementations own device-specific initialization and teardown.
// The interface deliberately exposes no CUDA or vendor-specific types.
class Backend {
public:
    virtual ~Backend() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    virtual Status initialize() = 0;
    virtual Status shutdown() = 0;
};

} // namespace gcore
