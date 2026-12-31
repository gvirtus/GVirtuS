#pragma once

#include <gvirtus/communicators/Communicator.h>

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>

namespace gvirtus::backend {
/**
 * Routines that read their input from the connection, or write their output to
 * it, while they work: large copies overlap the network with the PCIe bus. The
 * messages have the usual format. Plugins add them when they are loaded.
 */
struct Streaming {
  communicators::Communicator &connection;
  std::uint64_t payload;  ///< bytes of the request still to be read
  /** Changes when contexts may have been destroyed, and with them what they own. */
  std::uint64_t generation;
  /** Starts a successful reply; the routine must then write exactly size bytes. */
  std::function<void(std::uint64_t size)> reply;

  /** Returns the exit code, not used after reply(). An exception ends the connection. */
  using Routine = int (*)(Streaming &);

  /** Defined in the library shared by the server and its plugins. */
  static std::unordered_map<std::string, Routine> &Routines();
};
}  // namespace gvirtus::backend
