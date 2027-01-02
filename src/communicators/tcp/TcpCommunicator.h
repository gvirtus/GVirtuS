/*
 * gVirtuS -- A GPGPU transparent virtualization component.
 *
 * Copyright (C) 2009-2010  The University of Napoli Parthenope at Naples.
 *
 * This file is part of gVirtuS.
 *
 * gVirtuS is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * gVirtuS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with gVirtuS; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA
 *
 * Written by: Giuseppe Coviello <giuseppe.coviello@uniparthenope.it>,
 *             Department of Applied Science
 */

/**
 * @file   TcpCommunicator.h
 * @author Giuseppe Coviello <giuseppe.coviello@uniparthenope.it>
 * @date   Thu Oct 8 12:08:33 2009
 *
 * @brief
 *
 *
 */

#pragma once

#include "gvirtus/communicators/Communicator.h"

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace gvirtus::communicators {
/**
 * TcpCommunicator implements a Communicator for the TCP/IP socket.
 */
class TcpCommunicator : public Communicator {
 public:
  TcpCommunicator() = default;
  TcpCommunicator(const std::string &communicator);
  TcpCommunicator(const char *hostname, std::uint16_t port);
  TcpCommunicator(int fd, const char *hostname);
  ~TcpCommunicator() override;
  void Serve() override;
  const Communicator *Accept() const override;
  void Connect() override;
  size_t Read(char *buffer, size_t size) override;
  size_t Write(const char *buffer, size_t size) override;
  void Sync() override;
  void SetPatience(int seconds) override;
  bool PeerClosed() const override;
  void Close() override;
  void StopListening() override { CloseDescriptor(); }

  std::string to_string() override { return "tcpcommunicator"; }

  /** Descriptor of the connected (or listening) socket. */
  int NativeHandle() const override { return mSocketFd; }
  std::unique_ptr<Communicator> Adopt(int fd) const override;

  /**
   * Coalesces small writes until Sync(), Read() or Close(). One GVirtuS request
   * is several Write() calls; without coalescing each becomes its own packet.
   */
  void SetBuffered(bool buffered);

 private:
  void Look() const;
  bool Late() const;
  /** The next wait for the peer lasts at most until the deadline. */
  void LimitWait();
  std::chrono::steady_clock::time_point mDeadline{};  // none
  /** Releases the descriptor without shutting down a socket shared after fork(). */
  void CloseDescriptor();
  void WriteFully(const char *buffer, size_t size);
  void Flush();
  size_t Receive(char *buffer, size_t size);

  bool mBuffered = false;
  std::vector<char> mPending;
  std::vector<char> mInbound;  // read-ahead, valid in [mInboundHead, mInboundTail)
  size_t mInboundHead = 0;
  size_t mInboundTail = 0;
  std::string mHostname;
  char *mInAddr = nullptr;
  int mInAddrSize = 0;
  std::uint16_t mPort = 0;
  int mSocketFd = -1;
};
}  // namespace gvirtus::communicators
