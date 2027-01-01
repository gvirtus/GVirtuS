/**
 * Device memory for the arrays that a program keeps in its own memory, and that a kernel needs. The plugin of the
 * runtime knows how to get it, all the others use it: hence this library holds the functions.
 */
#pragma once
#include <cstddef>

namespace gvirtus::common::device_stage {

struct Provider {
    /** Device memory with this content, if any. Null if there is none. */
    void *(*allocate)(size_t size, const void *content) = nullptr;
    /** Waits for the kernels that use it. */
    bool (*wait)() = nullptr;
    bool (*fetch)(void *target, const void *device, size_t size) = nullptr;
    void (*release)(void *device) = nullptr;
};

Provider &Functions();

}  // namespace gvirtus::common::device_stage
