#pragma once

#include <gvirtus/communicators/Communicator.h>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace gvirtus::backend {
/**
 * A large copy whose content travels on the lanes of the session, see common::LaneHeader. The thread that serves the
 * request moves blocks between the device and a ring of pinned memory; the threads of the lanes move them between the
 * ring and the network. Nobody else knows about CUDA here, nor there about the network.
 *
 * It waits for the lanes as long as they can still do something: see Alive.
 */
class Transfer {
 public:
  struct Block {
    int index = -1;  ///< in the ring; -1 if the content was thrown away after an error
    std::uint64_t offset = 0, size = 0;
  };
  /** Asked from time to time during a wait: false if the client has gone. */
  using Alive = std::function<bool()>;

  /**
   * Number 0 is never used. The ring must live until Finish() has returned. Only the blocks in `free` are used, from
   * this moment: the others, of a previous copy, are never touched.
   */
  static std::shared_ptr<Transfer> Begin(std::uint64_t number, std::uint64_t total, bool to_device,
                                         std::vector<char *> ring, const std::vector<int> &free, size_t block,
                                         Alive alive);

  /** To the device: the next block that arrived. False when all the content has. Throws if the client, or a lane,
   *  has gone. */
  bool Arrived(Block &block);
  /** From the device: this block can be sent. */
  void Ready(const Block &block);
  /** A block that is free, or -1: none now, or after a failure. Those that arrive return with Release(). */
  int Free(bool wait);
  void Release(int index);
  bool HasFree();
  bool HasArrived();
  /** The rest will not come, or is not wanted: the lanes stop using the ring. */
  void Fail();
  /** Waits until no lane uses the ring. */
  void Finish();

  size_t block_size() const { return mBlock; }

  /** The life of a lane, from its first message until the client closes it. */
  static void Serve(communicators::Communicator &lane);
  /** Lanes that have a message of a copy whose request has not arrived. */
  static int Waiting();

 private:
  Transfer() = default;
  template <class Condition>
  void Wait(std::unique_lock<std::mutex> &lock, const Alive &alive, Condition condition);
  void Receive(communicators::Communicator &lane, std::uint64_t offset, std::uint64_t size, std::uint32_t packed);
  void Send(communicators::Communicator &lane, bool pack);
  static std::shared_ptr<Transfer> Find(std::uint64_t number, communicators::Communicator &lane);

  std::mutex mMutex;
  std::condition_variable mChanged;
  std::uint64_t mNumber = 0, mTotal = 0;
  std::uint64_t mMoved = 0;  // bytes announced by the lanes, or given to them
  std::uint64_t mTaken = 0;  // bytes that the thread of the request has seen
  bool mToDevice = false, mFailed = false;
  bool mBroken = false;  // a part will never come
  int mUsers = 0;  // lanes that hold a block
  std::vector<char *> mRing;
  size_t mBlock = 0;
  std::deque<int> mFree;
  std::deque<Block> mFull;
  Alive mAlive;
};
}  // namespace gvirtus::backend
