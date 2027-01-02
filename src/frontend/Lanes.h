/**
 * Large copies on several connections at once. A client process has one set of lanes for each server, opened
 * at the first copy that is worth it, and a thread for each. A copy is cut in parts, and a lane takes the next one when
 * it is free.
 */
#pragma once

#include <gvirtus/communicators/Communicator.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace gvirtus::frontend::lanes {
/** Opens as many connections of the session with a server, each of them a lane. Throws if one fails. */
using Open = std::function<std::vector<std::shared_ptr<communicators::Communicator>>(int server, unsigned count)>;
void Configure(Open open);
/**
 * What the server accepts, 0 until it is known; what is best for this connection, the smallest copy worth it, and
 * whether the network is so slow that the content should be packed, see communicators/Pack.h. Opening the lanes takes
 * time: they are opened when the copies worth it, the next one included, reach `before` bytes. Not waited for if the
 * user asked for a number of lanes.
 */
void SetLimit(int server, unsigned lanes, unsigned best = 4, size_t least = size_t{4} << 20, bool pack = false,
              size_t before = 0);

/** The right to use the lanes of the current server for one copy. */
class Turn {
 public:
  /** False if the copy is too small, the lanes are in use by another thread, or there are none. */
  static bool Take(Turn &turn, size_t size);
  ~Turn();
  std::uint64_t transfer() const { return mTransfer; }
  std::uint32_t part() const { return mPart; }
  /**
   * Moves the content, after the server was asked for the copy. Returns the bytes moved: fewer than size if the server
   * gave up, and then its reply says why. Throws if a connection fails.
   */
  size_t Move(char *host, size_t size, bool to_device);

 private:
  void *mPool = nullptr;
  std::uint64_t mTransfer = 0;
  std::uint32_t mPart = 0;
};
}  // namespace gvirtus::frontend::lanes
