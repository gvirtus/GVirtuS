/**
 * Memory of the server at addresses that the client uses for memory of its own. A block of pinned memory has a
 * counterpart on the server; at the same address, what a kernel receives needs no change, and a number that looks like
 * an address stays what it is. The session reserves the addresses of the client, the plugin of the runtime places the
 * blocks: hence this library holds them.
 */
#pragma once
#include <cstddef>
#include <cstdint>

namespace gvirtus::common::host_places {

/** These addresses, which the session has mapped without access, are kept for the client. Whole pages. */
void Reserve(std::uint64_t first, std::uint64_t last);

/**
 * Makes the pages of this block accessible, filled with zeros unless another block is there. False, and nothing
 * changes, if this process uses any of them for something else. Blocks can have pages in common.
 */
bool Take(std::uint64_t address, std::uint64_t size);

/** The opposite, for a block that was taken. False if it was not. */
bool Return(std::uint64_t address);

/** True if this is the address of a block that was taken. */
bool Taken(std::uint64_t address);

}  // namespace gvirtus::common::host_places
