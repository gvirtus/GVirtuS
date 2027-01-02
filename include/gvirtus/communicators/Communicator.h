#pragma once

#include <poll.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include "Endpoint.h"

namespace gvirtus::communicators {
/**
 * Communicator is an abstract class that implements a simple stream oriented
 * mechanism for communicating with two end points.
 * Communicator use a client/server approach, for having a Communicator server
 * the application must call Serve() and the Accept() for accepting the
 * connection by clients and communicating to them.
 * The client has to use just the Connect() method.
 * For sending and receiving data through the communicator is possible the use
 * the input and output stream. Warning: _never_ try to communicate through the
 * streams of a server Communicator, for communicating with the client the
 * Communicator returned from the Accept() must be used.
 */
class Communicator {
 public:
  /**
   * Creates a new communicator. The real type of the communicator and his
   * parameters are obtained from the ConfigFile::Element @arg config.
   *
   * @param config the ConfigFile::Element that stores the configuration.
   *
   * @return a new Communicator.
   */

  virtual ~Communicator() = default;

  /**
   * Sets the communicator as a server.
   */
  virtual void Serve() = 0;

  /**
   * Accepts a new connection. The call to the first Accept() must follow a
   * call to Serve().
   *
   * @return a Communicator to the connected peer.
   */
  virtual const Communicator *Accept() const = 0;

  /**
   * Sets the communicator as a client and connects it to the end point
   * specified in the ConfigFile::Element used to build this Communicator.
   */
  virtual void Connect() = 0;

  virtual size_t Read(char *buffer, size_t size) = 0;
  virtual size_t Write(const char *buffer, size_t size) = 0;
  virtual void Sync() = 0;

  /**
   * Closes the connection with the end point.
   */
  virtual void Close() = 0;

  virtual std::string to_string() { return "communicator"; }

  /**
   * Descriptor that can be handed to another process, or -1 when the transport
   * state lives in this process only (RDMA queue pairs).
   */
  virtual int NativeHandle() const { return -1; }

  /** False if a connection, or a listener, does not survive a fork(): its state is in this process only. */
  virtual bool Inheritable() const { return true; }

  /**
   * So many seconds from now, a wait for the peer becomes an error, however much has arrived: a slow peer must not
   * hold more than a silent one. 0 removes the limit.
   */
  virtual void SetPatience(int /*seconds*/) {}

  /**
   * How long a wait for the peer looks for news without sleeping. To be woken takes longer than to serve most calls:
   * worth it where the next message usually comes at once. Transports that cannot do it ignore it.
   */
  virtual void SetSpin(std::chrono::microseconds) {}

  /**
   * True once the peer has closed the connection or has died, even if data that
   * it sent is still to be read. It may be called while another thread uses the
   * connection.
   */
  virtual bool PeerClosed() const {
    pollfd state{NativeHandle(), 0, 0};
#ifdef POLLRDHUP
    state.events = POLLRDHUP;
#endif
    return state.fd >= 0 && ::poll(&state, 1, 0) > 0;
  }

  /**
   * Reads exactly size bytes. A peer that disappears in the middle of a message
   * is an error: the partial content must never be interpreted.
   */
  void ReadExact(char *buffer, size_t size) {
    if (Read(buffer, size) != size)
      throw std::string("Communicator: connection closed in the middle of a message.");
  }

  virtual void run(){};

  /** Stops accepting connections and releases the listening address. */
  virtual void StopListening() {}

  /**
   * Wraps a connected descriptor received from another process. Only transports
   * with a NativeHandle() support it.
   */
  virtual std::unique_ptr<Communicator> Adopt(int /*fd*/) const { return nullptr; }

  /**
   * Opens a second listener reserved to the threads of one client process, for
   * transports whose connections cannot be handed to another process.
   */
  virtual std::unique_ptr<Communicator> SessionListener(std::uint16_t &port) const {
    port = 0;
    return nullptr;
  }

 private:
};

using create_t = std::shared_ptr<Communicator>(std::shared_ptr<Endpoint>);

}  // namespace gvirtus::communicators
