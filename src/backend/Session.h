#pragma once

#include <gvirtus/backend/Handler.h>
#include <gvirtus/common/LD_Lib.h>
#include <gvirtus/communicators/Communicator.h>
#include <gvirtus/communicators/Security.h>

#include <atomic>
#include <condition_variable>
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

  Session(HandlerList &handlers, const communicators::Communicator &listener,
          int server_pid, const communicators::Security &security, log4cplus::Logger logger)
      : mHandlers(handlers), mListener(listener), mServerPid(server_pid), mSecurity(security), mLogger(logger) {}

  /** Serves requests until every connection of the session is closed. */
  void Run(std::unique_ptr<communicators::Communicator> client);

 private:
  enum class Stage {
    First,     // the connection that may start the session
    Sibling,   // a further one, whose session request is still to be read
    Accepted,  // a further one, whose session request was answered
  };
  void Serve(std::shared_ptr<communicators::Communicator> client, Stage stage);
  void Spawn(std::shared_ptr<communicators::Communicator> client, Stage stage);
  /** Returns true when the connection now belongs to another process. */
  bool Join(communicators::Communicator &client, const std::string &id, std::uint16_t &port);
  void AcceptDescriptors(int socket);

  /** Ends the process when the client has gone but a request does not return. */
  void Watch();

  void WaitFor(std::uint64_t order);
  void Completed(std::uint64_t order);

  HandlerList &mHandlers;
  const communicators::Communicator &mListener;
  int mServerPid;
  const communicators::Security &mSecurity;
  std::string mId;
  log4cplus::Logger mLogger;
  std::unique_ptr<communicators::Communicator> mSibling;
  std::uint16_t mPort = 0;
  std::mutex mMutex;
  std::condition_variable mIdle;
  int mActive = 0;
  std::list<std::weak_ptr<communicators::Communicator>> mConnections;
  // Ordering of one-way requests, see common::RequestHeader.
  std::atomic<std::uint64_t> mWatermark{0};
  std::set<std::uint64_t> mEarly;
  std::mutex mOrderMutex;
  std::condition_variable mOrdered;
  std::atomic<std::uint64_t> mGeneration{0};  // see Streaming
};
}  // namespace gvirtus::backend
