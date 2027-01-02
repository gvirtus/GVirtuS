#pragma once

#include <signal.h>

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
    int server = 0;         ///< of the memory or, for a host block, of its remote address
    std::uint64_t id = 0;   ///< of an ordinary allocation of device memory: never given to another. Otherwise 0
  };

  /** For device memory: the copy of a block of pinned memory, that the program sees too. */
  static constexpr unsigned kMirror = 1;
  static void Add(const void *base, size_t size, Kind kind, unsigned flags = 0);
  /**
   * Device memory that the backend has just allocated. False, and nothing is recorded, if this process uses some of
   * its addresses for memory of its own: a pointer there could not say which of the two it means.
   */
  static bool AddDevice(const void *base, size_t size);
  /** Removes the range starting at base; returns false if there is none. */
  static bool Remove(const void *base, Range *range = nullptr);
  /** Puts back what Remove() took away. */
  static void Restore(const Range &range);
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
 * For the same reason a page in use by the host is periodically written back and
 * read again. Only the bytes that the host changed are sent: small blocks share a
 * page, and the others may be in use by a kernel of another thread.
 *
 * Other threads must not see a block whose content is still arriving. If there are
 * any, it is written behind the protection of its pages, which stay inaccessible.
 */
class ManagedMemory {
 public:
  /** Writes into host memory that is protected; null where it is accessible. */
  using Store = void (*)(void *host, const void *data, size_t size);
  struct Callbacks {
    bool (*push)(void *remote, const void *host, size_t size);
    /** `wait`: only once the device is idle. */
    bool (*pull)(void *host, const void *remote, size_t size, bool wait, Store store);
    /** Sends the given (offset, size) parts of a block. */
    bool (*patch)(void *remote, const void *host, const std::vector<std::pair<size_t, size_t>> &parts);
    /**
     * Optional. A number that changes whenever this process gives work to the device, or 0 if the device never
     * waits for this process; then pull() can wait for the device while other threads wait for the page.
     */
    unsigned long (*activity)() = nullptr;
    /** Waits until the device is idle. */
    bool (*wait)() = nullptr;
  };
  /** While one exists, this thread does not look at protected memory: what it waits for may hold the locks. */
  struct Transport {
    Transport();
    ~Transport();
  };
  /**
   * While one exists, a copy from the device can be written straight into [target, target + size), which belongs to a
   * shared block that the device never saw: what it holds is only here, and need not go there to come back. Converts
   * to false if the block is in another state; then the copy has to be made on the server. The other blocks are not
   * involved: no operation of another thread can protect this one meanwhile.
   */
  class Receiving {
   public:
    Receiving(const void *target, size_t size);
    ~Receiving();
    Receiving(const Receiving &) = delete;
    Receiving &operator=(const Receiving &) = delete;
    explicit operator bool() const { return mGood; }

   private:
    bool mGood = false;
  };
  static void SetCallbacks(const Callbacks &callbacks);
  /**
   * The program, or a library such as UCX, sets or asks its action for a signal, as with sigaction(). True if the
   * signal is one of those that resolve page faults: the action is kept for the faults that have nothing to do with the
   * GPU.
   */
  static bool Handler(int number, const struct sigaction *action, struct sigaction *old);
  /**
   * Maps [address, address + size); false if the range is already in use. The
   * block may share its pages with others. `initialized` tells that the backend
   * holds a meaningful content.
   */
  static bool Map(void *address, size_t size, bool initialized = false);
  /**
   * Tracks an existing block, whose current content belongs to the host. Without
   * `whole_pages` it may share its first and last page with anything, even with the
   * stack or the lists of malloc(): these are never protected, but compared before
   * each launch and after each wait. So is a small block as a whole.
   */
  static void Attach(void *host, void *remote, size_t size, bool whole_pages);
  static void Unmap(void *address);
  /**
   * Called before any operation that may let the device access memory. Its result is for Recall(). `only_waits`: the
   * operation gives no work to the device, which then has no use for what it never saw.
   */
  static unsigned long ReleaseToDevice(bool only_waits = false);
  /**
   * Called when that operation has been requested. Meanwhile another thread may have
   * fetched a page that it shares with this one, without the effects of the request.
   */
  static void Recall(unsigned long released);
  /** Whether some memory is compared, as Attach() says: only ReceiveFromDevice() brings there what the device wrote. */
  static bool Compares();
  /** Called after an operation that may have waited for the device. */
  static void ReceiveFromDevice();
  /** Threads of this library do not count as threads of the program. */
  static void DeclareHelperThread();
  /** True if kernel calls on this range could fail with EFAULT. */
  static bool Overlaps(const void *address, size_t size);
};
}  // namespace gvirtus::frontend
