/** What the backend asks of an allocator of the program. The answer is an address, if one was asked for. */
#pragma once
#include <cstdint>

namespace gvirtus::jpeg {
enum Operation { kAllocateDevice, kFreeDevice, kAllocatePinned, kFreePinned };
struct Request {
    std::uint64_t address, size, stream;
    std::int32_t device, reserved;
};
}  // namespace gvirtus::jpeg
