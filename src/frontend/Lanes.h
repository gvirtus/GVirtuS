/**
 * Large copies on several connections at once. A client process has one set of lanes, opened at the first copy that is
 * worth it, and a thread for each. A copy is cut in parts, and a lane takes the next one when it is free.
 */
#pragma once

#include <gvirtus/communicators/Communicator.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace gvirtus::frontend::lanes {
/** Opens a connection of this session that is a lane. Throws. */
using Open = std::function<std::shared_ptr<communicators::Communicator>()>;
void Configure(Open open);
/**
 * What the server accepts, 0 until it is known; what is best for this connection, the smallest copy worth it, and
 * whether the network is so slow that the content should be packed, see communicators/Pack.h.
 */
void SetLimit(unsigned lanes, unsigned best = 4, size_t least = size_t{4} << 20, bool pack = false);

/** The right to use the lanes for one copy. */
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
