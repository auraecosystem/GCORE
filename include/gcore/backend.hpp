#pragma once

#include <string_view>

#include "gcore/status.hpp"

namespace gcore {

// Device-specific lifecycle stays behind this vendor-neutral boundary.
class Backend {
public:
    virtual ~Backend() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    virtual Status initialize() = 0;
    virtual Status shutdown() = 0;
};

} // namespace gcore
