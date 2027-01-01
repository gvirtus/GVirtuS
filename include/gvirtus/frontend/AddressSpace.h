#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace gvirtus::frontend {
/**
 * Device allocations of this process, by address range. Wrappers use it to tell
 * device pointers from host pointers without asking the backend.
 */
class AddressSpace {
 public:
  enum class Kind { Device, Managed, PinnedHost };
  struct Range {
    std::uintptr_t base;
    size_t size;
    Kind kind;
    int device;
    unsigned flags;
    std::uintptr_t remote;  ///< backend address of a host block, 0 if it has none
  };

  static void Add(const void *base, size_t size, Kind kind, unsigned flags = 0);
  /** Removes the range starting at base; returns false if there is none. */
  static bool Remove(const void *base, Range *range = nullptr);
  static bool Find(const void *address, Range *range = nullptr);
  static bool IsDevice(const void *address);
  /** Quick test: false if there is no host block at all. */
  static bool HasPinned();
  /** Associates a host block with its copy in the backend. */
  static void SetRemote(const void *base, const void *remote);
  /** The host block that has this address in the backend. */
  static bool FindRemote(const void *remote, Range *range);
};

/**
 * Host memory that the device can access: managed allocations and mapped pinned
 * blocks. The backend holds a copy; managed memory has the same address on both
 * sides. The side that wrote last owns the content. Before a request that may let
 * the device run, regions written by the host are sent to the backend and become
 * inaccessible here; the first host access afterwards, caught as a page fault,
 * brings the content back. Managed memory waits for the device first. Pinned
 * memory does not: programs may exchange flags with a running kernel through it.
 * For the same reason only the bytes that the host changed are sent, and a page
 * in use by the host is periodically written back and read again.
 */
class ManagedMemory {
 public:
  struct Callbacks {
    bool (*push)(void *remote, const void *host, size_t size);
    /** `wait`: only once the device is idle. */
    bool (*pull)(void *host, const void *remote, size_t size, bool wait);
    /** Sends the given (offset, size) parts of a block. */
    bool (*patch)(void *remote, const void *host, const std::vector<std::pair<size_t, size_t>> &parts);
  };
  static void SetCallbacks(const Callbacks &callbacks);
  /**
   * Maps [address, address + size); false if the range is already in use. The
   * block may share its pages with others. `initialized` tells that the backend
   * holds a meaningful content.
   */
  static bool Map(void *address, size_t size, bool initialized = false);
  /**
   * Tracks an existing block, whose current content belongs to the host. Without
   * `whole_pages` it may share its pages with anything, even with the stack: it
   * is never protected, but compared before each launch and after each wait.
   */
  static void Attach(void *host, void *remote, size_t size, bool whole_pages);
  static void Unmap(void *address);
  /** Called before any operation that may let the device access memory. */
  static void ReleaseToDevice();
  /** Called after an operation that may have waited for the device. */
  static void ReceiveFromDevice();
  /** True if kernel calls on this range could fail with EFAULT. */
  static bool Overlaps(const void *address, size_t size);
};
}  // namespace gvirtus::frontend
