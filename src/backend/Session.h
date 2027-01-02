#pragma once

#include <gvirtus/backend/Handler.h>
#include <gvirtus/common/LD_Lib.h>
#include <gvirtus/communicators/Communicator.h>
#include <gvirtus/communicators/Security.h>

#include <atomic>
#include <condition_variable>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace gvirtus::backend {

/**
 * Serves one client process from a dedicated backend process.
 *
 * The first connection makes this process the leader of the session. Every
 * further thread of the client opens its own connection, which is routed here,
 * so that all of them share one CUDA context while different clients never do.
 */
class Session {
 public:
  using HandlerList = std::vector<std::shared_ptr<common::LD_Lib<Handler>>>;

  /**
   * `settled` is called once the first client is known to have the right to be here, and before any request of the
   * session is executed. If it throws a string, the session ends. `describe` writes the answer to
   * common::kServersRoutine.
   */
  Session(HandlerList &handlers, const communicators::Communicator &listener, int server_pid,
          const communicators::Security &security, log4cplus::Logger logger, std::function<void()> settled = [] {},
          std::function<void(communicators::Buffer &)> describe = nullptr)
      : mHandlers(handlers), mListener(listener), mServerPid(server_pid), mSecurity(security), mLogger(logger),
        mSettled(std::move(settled)), mDescribe(std::move(describe)) {}

  /** Serves requests until every connection of the session is closed. */
  void Run(std::unique_ptr<communicators::Communicator> client);

 private:
  enum class Stage {
    First,     // the connection that may start the session
    Sibling,   // a further one, whose session request is still to be read
    Handed,    // a further one, whose session request was read by another process
  };
  void Serve(std::shared_ptr<communicators::Communicator> client, Stage stage);
  void Spawn(std::shared_ptr<communicators::Communicator> client, Stage stage);
  /** Introduces the client, which is a stranger until this returns. False if it now belongs to another process. */
  bool Welcome(std::shared_ptr<communicators::Communicator> &client, Stage stage);
  void Forget(const std::shared_ptr<communicators::Communicator> &connection);
  /** Returns true when the connection now belongs to another process. */
  bool Join(communicators::Communicator &client, const std::string &id, std::uint16_t &port);
  void AcceptDescriptors(int socket);

  /** Ends the process when the client has gone but a request does not return, or a lane waits for one. */
  void Watch();

  /** Reserves here the addresses that the client uses: see common::kAddressesRoutine. */
  static void Avoid(communicators::Buffer &request);

  void WaitFor(std::uint64_t order);
  void Completed(std::uint64_t order);
  /** A request may have been lost: whoever waits for it gets an error. */
  void Broken();

  HandlerList &mHandlers;
  const communicators::Communicator &mListener;
  int mServerPid;
  const communicators::Security &mSecurity;
  std::string mId;
  log4cplus::Logger mLogger;
  std::function<void()> mSettled;
  std::function<void(communicators::Buffer &)> mDescribe;
  std::unique_ptr<communicators::Communicator> mSibling;
  std::uint16_t mPort = 0;
  std::mutex mMutex;
  std::condition_variable mIdle;
  int mActive = 0;
  int mLanes = 0;  // among the active connections
  bool mOpen = false;  // settled: the further connections may send requests
  std::list<std::weak_ptr<communicators::Communicator>> mConnections;
  std::list<std::weak_ptr<communicators::Communicator>> mStrangers;  // not yet authenticated, the oldest first
  std::condition_variable mRoom;
  std::condition_variable mOpened;
  // Ordering of one-way requests, see common::RequestHeader.
  std::atomic<std::uint64_t> mWatermark{0};
  std::set<std::uint64_t> mEarly;
  bool mBroken = false;
  std::mutex mOrderMutex;
  std::condition_variable mOrdered;
  std::atomic<std::uint64_t> mGeneration{0};  // see Streaming
};
}  // namespace gvirtus::backend
