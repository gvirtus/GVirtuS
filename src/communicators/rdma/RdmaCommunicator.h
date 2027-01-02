//
// Created by Mariano Aponte on 07/12/23.
//

#pragma once

#include "gvirtus/communicators/Communicator.h"

#include <rdma/rdma_cma.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gvirtus::communicators {

/**
 * Byte stream over a reliable-connected queue pair (InfiniBand or RoCE).
 *
 * Both peers pre-post a ring of registered receive buffers before the
 * connection is established and exchange SEND messages of at most one buffer.
 * Read() consumes them as a stream, so message boundaries never have to match
 * between the peers. A buffer is re-posted once consumed; explicit credits keep
 * the sender from overrunning the ring.
 */
class RdmaCommunicator : public Communicator {
 public:
  RdmaCommunicator(const std::string &hostname, const std::string &port);
  ~RdmaCommunicator() override;

  RdmaCommunicator(const RdmaCommunicator &) = delete;
  RdmaCommunicator &operator=(const RdmaCommunicator &) = delete;

  void Serve() override;
  const Communicator *Accept() const override;
  void Connect() override;
  size_t Read(char *buffer, size_t size) override;
  size_t Write(const char *buffer, size_t size) override;
  void Sync() override;
  void Close() override;

  std::string to_string() override { return "rdmacommunicator"; }

  /** Port the listener is bound to; meaningful after Serve() with port 0. */
  std::uint16_t ListeningPort() const;
  void StopListening() override;
  bool PeerClosed() const override;
  bool Inheritable() const override { return false; }
  void SetPatience(int seconds) override {
    mDeadline = seconds > 0 ? std::chrono::steady_clock::now() + std::chrono::seconds(seconds)
                            : std::chrono::steady_clock::time_point::max();
  }
  std::unique_ptr<Communicator> SessionListener(std::uint16_t &port) const override;

 private:
  static constexpr size_t kChunkSize = 256 * 1024;
  static constexpr int kRingDepth = 32;  // data buffers per direction

  struct Received {
    int slot;
    size_t length;
    size_t offset;
  };

  explicit RdmaCommunicator(rdma_cm_id *id);
  void SetupQueuePair();
  void PostReceive(int slot);
  void PostSend(size_t length, std::uint32_t credits, int slot);
  void ReturnCredits();
  void Probe();
  int AcquireSendSlot();
  /** Handles one completion; returns false if none arrived without blocking. */
  bool Progress(bool wait);
  void FlushChunk();
  void Destroy();

  std::string mHostname;
  std::string mPort;

  rdma_event_channel *mChannel = nullptr;
  rdma_cm_id *mId = nullptr;
  rdma_cm_id *mListenId = nullptr;
  ibv_pd *mPd = nullptr;
  ibv_comp_channel *mCompletionChannel = nullptr;
  ibv_cq *mCq = nullptr;
  ibv_mr *mRecvMr = nullptr;
  ibv_mr *mSendMr = nullptr;
  char *mRecvRing = nullptr;
  char *mSendRing = nullptr;

  std::vector<int> mFreeSend;
  std::vector<Received> mReceived;  // FIFO, consumed from mReceivedHead
  size_t mReceivedHead = 0;
  int mCurrentSend = -1;
  size_t mCurrentFill = 0;
  int mSendCredits = 0;
  std::uint32_t mCreditsToReturn = 0;
  bool mConnected = false;
  bool mPeerClosed = false;
  bool mProbing = false;
  std::chrono::steady_clock::time_point mDeadline = std::chrono::steady_clock::time_point::max();
};
}  // namespace gvirtus::communicators
