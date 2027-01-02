#pragma once

#include <memory>
#include <string>

#include "Communicator.h"

namespace gvirtus::communicators {
/**
 * Optional protection of the connections between frontend and backend, section
 * "security" of the configuration file. Both sides must agree:
 *
 *   none          no protection (default)
 *   authenticate  the peers prove that they know the shared key, then exchange
 *                 data in clear: keeps strangers out, on a trusted network
 *   encrypt       TLS 1.3: confidentiality and integrity of everything
 */
struct Security {
  enum class Mode { None, Authenticate, Encrypt };
  Mode mode = Mode::None;
  std::string keyFile;

  bool enabled() const { return mode != Mode::None; }

  /** Throws if the section is malformed: never falls back to no protection. */
  static Security Load(const std::string &configuration);

  /** Throws if connections could not be protected: the key is missing or bad, or the implementation is not there. */
  void Check() const;

  /**
   * Takes over a connection on which the session request was already exchanged
   * in clear. Throws if the peer does not have the key, or if it means another
   * session. Returns the connection to use from now on.
   */
  std::shared_ptr<Communicator> Protect(std::shared_ptr<Communicator> connection, bool server,
                                        const std::string &session) const;
};

/** Entry point of the library that contains the implementation, loaded on demand. */
using protect_t = Communicator *(std::shared_ptr<Communicator> connection, bool encrypt, bool server,
                                 const std::string &key_file, const std::string &session);
using check_key_t = void(const std::string &key_file);
}  // namespace gvirtus::communicators
