#pragma once

#include <cstdint>

namespace gvirtus::common {
/**
 * Request that binds a connection to a client process. Payload: session id
 * string. Reply: protocol version, then the port reserved to further connections
 * of the same session (0 = use the main one).
 */
constexpr const char *kSessionRoutine = "gvirtusSession";
constexpr std::uint32_t kSessionVersion = 4;

/**
 * Exit codes produced by GVirtuS itself, outside the range of any CUDA API: the
 * status codes of NPP are negative, from -1 to -9999.
 */
constexpr int kUnknownRoutine = -0x47560001;
constexpr int kHandlerFailure = -0x47560002;
constexpr int kTransportFailure = -0x47560003;
/** Added to deferred errors that do not belong to the CUDA runtime or driver. */
constexpr int kForeignError = 1 << 16;
}  // namespace gvirtus::common
