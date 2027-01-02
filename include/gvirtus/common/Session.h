#pragma once

#include <cstdint>

namespace gvirtus::common {
/**
 * Request that binds a connection to a client process. Payload: session id
 * string, then the version of the client. Reply: SessionReply.
 */
constexpr const char *kSessionRoutine = "gvirtusSession";
constexpr std::uint32_t kSessionVersion = 11;
struct SessionReply {
  std::uint32_t version;
  std::uint32_t port;   ///< for further connections of the same session, or 0: the main one
  std::uint32_t lanes;  ///< that the server accepts, or 0
  std::uint32_t fresh;  ///< 1 if this connection started the session, 0 if it joined one
};
constexpr std::uint32_t kLanesLimit = 16;
/**
 * The client could not deliver a one-way request. Those that follow it would wait for ever, so the server makes them
 * fail. It travels on a connection of its own, and has no reply.
 */
constexpr const char *kLostRoutine = "gvirtusLost";

/**
 * Before any request that uses CUDA: where the client has memory of its own, so that the device memory goes elsewhere.
 * u64 count, then as many pairs of u64, first address and the one after the last. Whoever does not know it ignores it.
 */
constexpr const char *kAddressesRoutine = "gvirtusAddresses";
constexpr std::uint64_t kAddressesLimit = 1024;
/** Below this nothing is announced nor avoided: the driver needs some of these addresses. */
constexpr std::uint64_t kLowAddresses = std::uint64_t{1} << 42;

/**
 * Asked once by each client process, before anything else: the devices that it sees, if some of them belong to other
 * servers. No arguments. Reply: u32 number of the other servers; for each, as strings, suite, protocol, address and
 * port; u32 number of devices; for each, u32 server (0 is this one, then those of the list) and u32 number of the
 * device there. With nothing but zeros, the devices are those of this server.
 */
constexpr const char *kServersRoutine = "gvirtusServers";
constexpr std::uint32_t kServersLimit = 32;  ///< this one included
constexpr std::uint32_t kDevicesLimit = 1024;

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
