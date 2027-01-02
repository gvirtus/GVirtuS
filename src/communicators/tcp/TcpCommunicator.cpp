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
 * @file   TcpCommunicator.cpp
 * @author Giuseppe Coviello <giuseppe.coviello@uniparthenope.it>
 * @date   Thu Oct 8 12:08:33 2009
 *
 * @brief
 *
 *
 */
//#define DEBUG

#include "TcpCommunicator.h"

#ifndef _WIN32

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif

#else
#include <WinSock2.h>
static bool initialized = false;
#endif

#ifndef GVIRTUS_TCP_NO_PLUGIN_FACTORY
#include <gvirtus/communicators/Endpoint.h>
#include <gvirtus/communicators/Endpoint_Tcp.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>

using namespace std;
using gvirtus::communicators::TcpCommunicator;

namespace {
#ifndef _WIN32
void close_socket(int &fd) {
    if (fd < 0) return;
    ::shutdown(fd, SHUT_RDWR);
    ::close(fd);
    fd = -1;
}

constexpr int kConnect = 20;  // seconds
constexpr int kLook = 10;  // seconds between two looks at a connection on which nothing moves

void configure_socket(int fd) {
    const int enabled = 1;
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &enabled, sizeof(enabled));
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled));
    // A machine that stops, or a cable, closes nothing. Without these an idle connection would notice after two hours.
    const int idle = 15, interval = 5, probes = 6;
#ifdef TCP_KEEPIDLE
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
#elif defined(TCP_KEEPALIVE)
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof(idle));
#endif
#ifdef TCP_KEEPINTVL
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &interval, sizeof(interval));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &probes, sizeof(probes));
#endif
#ifdef TCP_RXT_CONNDROPTIME
    const int unacknowledged = 60;
    setsockopt(fd, IPPROTO_TCP, TCP_RXT_CONNDROPTIME, &unacknowledged, sizeof(unacknowledged));
#endif
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled, sizeof(enabled));
#endif
}
void limit_waits(int fd, int seconds, int microseconds = 0) {
    const timeval limit{seconds, microseconds};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof(limit));
}

/**
 * True if what was sent has not been acknowledged for long. The kernel itself gives up after a quarter of an hour.
 * TCP_USER_TIMEOUT would also end connections whose peer is alive but does not read, as a busy server may.
 */
bool unreachable(int fd) {
#ifdef __linux__
    constexpr unsigned kTries = 8, kSilence = 40000;  // the eighth comes after about 50 seconds
    tcp_info info{};
    socklen_t size = sizeof(info);
    return getsockopt(fd, IPPROTO_TCP, TCP_INFO, &info, &size) == 0 &&
           std::max(info.tcpi_retransmits, info.tcpi_probes) >= kTries && info.tcpi_last_ack_recv > kSilence;
#else
    (void)fd;
    return false;
#endif
}
#else
void limit_waits(int, int, int = 0) {}
void configure_socket(int fd) {
    const char enabled = 1;
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &enabled, sizeof(enabled));
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled));
}
#endif
}  // namespace

TcpCommunicator::TcpCommunicator(const std::string &communicator) {
#ifdef _WIN32
    if (!initialized) {
      WSADATA data;
      if (WSAStartup(MAKEWORD(2, 2), &data) != 0)
        throw "Cannot initialized WinSock.";
      initialized = true;
    }
#endif

    const char *separator = strstr(communicator.c_str(), "://");
    if (separator == nullptr)
        throw std::string("TcpCommunicator: Invalid endpoint '") + communicator + "'.";
    const char *valueptr = separator + 3;
    const char *portptr = strchr(valueptr, ':');
    if (portptr == NULL)
        throw std::string("TcpCommunicator: Port not specified.");
    const long port = strtol(portptr + 1, NULL, 10);
    if (port < 0 || port > 65535)
        throw std::string("TcpCommunicator: Port out of range in '") + communicator + "'.";
    mPort = static_cast<std::uint16_t>(port);

#ifdef _WIN32
    char *hostname = _strdup(valueptr);
#else
    char *hostname = strdup(valueptr);
#endif

    hostname[portptr - valueptr] = 0;
    mHostname = string(hostname);
    struct hostent *ent = gethostbyname(hostname);
    free(hostname);
    if (ent == NULL)
        throw "TcpCommunicator: Can't resolve hostname '" + mHostname + "'.";
    mInAddrSize = ent->h_length;
    mInAddr = new char[mInAddrSize];
    memcpy(mInAddr, *ent->h_addr_list, mInAddrSize);
}

TcpCommunicator::TcpCommunicator(const char *hostname, std::uint16_t port) {
    mHostname = string(hostname);
    struct hostent *ent = gethostbyname(hostname);
    if (ent == NULL)
        throw "TcpCommunicator: Can't resolve hostname '" + mHostname + "'.";
    mInAddrSize = ent->h_length;
    mInAddr = new char[mInAddrSize];
    memcpy(mInAddr, *ent->h_addr_list, mInAddrSize);
    mPort = port;
}

TcpCommunicator::TcpCommunicator(int fd, const char *hostname) {
    mSocketFd = fd;
    mHostname = hostname == nullptr ? std::string() : std::string(hostname);
    configure_socket(mSocketFd);
}

TcpCommunicator::~TcpCommunicator() {
    Close();
    delete[] mInAddr;
}

void TcpCommunicator::Serve() {
#ifdef DEBUG
    printf("TcpCommunicator::Serve() called\n");
#endif

    struct sockaddr_in socket_addr;

    if ((mSocketFd = ::socket(AF_INET, SOCK_STREAM, 0)) < 0)
        throw "TcpCommunicator: Can't create socket: " + std::string(strerror(errno)) + ".";

    memset((char *) &socket_addr, 0, sizeof(struct sockaddr_in));

    socket_addr.sin_family = AF_INET;
    socket_addr.sin_port = htons(mPort);
    // Honour the configured address. The protocol is unauthenticated, so a
    // loopback configuration must not be reachable from the network. Use
    // 0.0.0.0 to listen on every interface.
    if (mInAddr != nullptr && mInAddrSize == static_cast<int>(sizeof(socket_addr.sin_addr)))
        memcpy(&socket_addr.sin_addr, mInAddr, sizeof(socket_addr.sin_addr));
    else
        socket_addr.sin_addr.s_addr = INADDR_ANY;

    int on = 1;
    setsockopt(mSocketFd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    configure_socket(mSocketFd);

    int bindResult = ::bind(mSocketFd, (struct sockaddr *) &socket_addr, sizeof(struct sockaddr_in));
    if (bindResult != 0)
        throw "TcpCommunicator: Can't bind socket: " + std::string(strerror(errno)) + ".";

    int listenResult = ::listen(mSocketFd, 128);
    if (listenResult != 0)
        throw "TcpCommunicator: Can't listen from socket: " + std::string(strerror(errno)) + ".";

#ifdef DEBUG
    printf("TcpCommunicator::Serve() returned\n");
#endif
}

const gvirtus::communicators::Communicator *TcpCommunicator::Accept() const {
#ifdef DEBUG
    printf("TcpCommunicator::Accept() called\n");
#endif

    int client_socket_fd;
    struct sockaddr_in client_socket_addr;
#ifndef _WIN32
    socklen_t client_socket_addr_size;
#else
    int client_socket_addr_size;
#endif

    client_socket_addr_size = sizeof(struct sockaddr_in);
    do {
        client_socket_fd = ::accept(mSocketFd, (sockaddr *)&client_socket_addr,
                                  &client_socket_addr_size);
    } while (client_socket_fd < 0 && errno == EINTR);
    if (client_socket_fd < 0)
        throw "TcpCommunicator: Can't accept connection: " +
              std::string(strerror(errno)) + ".";

#ifdef DEBUG
    printf("TcpCommunicator::Accept() returned\n");
#endif
    auto *client = new TcpCommunicator(client_socket_fd, inet_ntoa(client_socket_addr.sin_addr));
    limit_waits(client_socket_fd, kLook);
    client->SetBuffered(true);
    return client;
}

void TcpCommunicator::Connect() {
#ifdef DEBUG
    printf("TcpCommunicator::Connect() called\n");
#endif

    struct sockaddr_in remote;
    memset(&remote, 0, sizeof(remote));

    if ((mSocketFd = ::socket(AF_INET, SOCK_STREAM, 0)) < 0)
        throw "TcpCommunicator: Can't create socket: " + std::string(strerror(errno)) + ".";

    remote.sin_family = AF_INET;
    remote.sin_port = htons(mPort);
    memcpy(&remote.sin_addr, mInAddr, mInAddrSize);

    configure_socket(mSocketFd);
#ifdef __linux__
    limit_waits(mSocketFd, kConnect);  // otherwise a machine that does not answer takes two minutes
#endif
    if (::connect(mSocketFd, (struct sockaddr *) &remote, sizeof(struct sockaddr_in)) != 0) {
        const std::string error = strerror(errno);
        Close();
        throw "TcpCommunicator: Can't connect to " + mHostname + ":" + std::to_string(mPort) + ": " + error + ".";
    }
    limit_waits(mSocketFd, kLook);
    SetBuffered(true);

#ifdef DEBUG
    printf("TcpCommunicator::Connect() returned\n");
#endif
}

void TcpCommunicator::SetBuffered(bool buffered) {
    if (!buffered) Flush();
    mBuffered = buffered;
}

void TcpCommunicator::Flush() {
    if (mPending.empty()) return;
    // Clear first: after a failed send the stream is unusable, and retrying the
    // same bytes from Close() would throw again.
    std::vector<char> pending;
    pending.swap(mPending);
    WriteFully(pending.data(), pending.size());
    pending.clear();
    mPending.swap(pending);  // keep the allocation
}

void TcpCommunicator::CloseDescriptor() {
    mPending.clear();
#ifndef _WIN32
    if (mSocketFd >= 0) ::close(mSocketFd);
#else
    if (mSocketFd >= 0) closesocket(mSocketFd);
#endif
    mSocketFd = -1;
}

void TcpCommunicator::Close() {
    if (mSocketFd >= 0) {
        try {
            Flush();
        } catch (const std::string &) {
            // The peer is gone; nothing left to deliver.
        }
    }
#ifndef _WIN32
    close_socket(mSocketFd);
#else
    if (mSocketFd >= 0) {
        shutdown(mSocketFd, SD_BOTH);
        closesocket(mSocketFd);
        mSocketFd = -1;
    }
#endif
}

std::unique_ptr<gvirtus::communicators::Communicator> TcpCommunicator::Adopt(int fd) const {
    std::unique_ptr<TcpCommunicator> client(new TcpCommunicator(fd, "session-peer"));
    limit_waits(fd, kLook);
    client->SetBuffered(true);
    return client;
}

/**
 * One recv(): returns the bytes available, at most size, or 0 at end of stream.
 * On Linux not through the C library, because the client redefines its functions for
 * the program (SystemCalls.cpp), with a lock that must not be taken here.
 */
size_t TcpCommunicator::Receive(char *buffer, size_t size) {
    for (;;) {
        LimitWait();
#ifndef _WIN32
#ifdef __linux__
        const ssize_t result = syscall(SYS_recvfrom, mSocketFd, buffer, size, 0, nullptr, nullptr);
#else
        const ssize_t result = recvfrom(mSocketFd, buffer, size, 0, nullptr, nullptr);
#endif
        if (result < 0 && errno == EINTR) continue;
        if (result < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            Look();
            continue;
        }
        if (result < 0)
            throw "TcpCommunicator: Receive failed: " + std::string(strerror(errno)) + ".";
#else
        const int chunk = static_cast<int>(std::min(
            size, static_cast<size_t>(std::numeric_limits<int>::max())));
        const int result = recv(mSocketFd, buffer, chunk, 0);
        if (result == SOCKET_ERROR) throw std::string("TcpCommunicator: Receive failed.");
#endif
        return static_cast<size_t>(result);
    }
}

void TcpCommunicator::SetPatience(int seconds) {
    const bool limited = mDeadline.time_since_epoch().count() != 0;
    mDeadline = {};
    if (seconds > 0)
        mDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    else if (limited && mSocketFd >= 0)
        limit_waits(mSocketFd, kLook);
}

bool TcpCommunicator::Late() const {
    return mDeadline.time_since_epoch().count() != 0 && std::chrono::steady_clock::now() >= mDeadline;
}

void TcpCommunicator::LimitWait() {
    if (mDeadline.time_since_epoch().count() == 0) return;
    if (Late()) throw std::string("TcpCommunicator: the peer does not answer.");
    const auto left = std::chrono::duration_cast<std::chrono::microseconds>(mDeadline - std::chrono::steady_clock::now());
    const int microseconds = std::max<int>(1000, static_cast<int>(left.count()));
    limit_waits(mSocketFd, microseconds / 1000000, microseconds % 1000000);
}

/** Nothing has moved for a while: decides whether to go on waiting. */
void TcpCommunicator::Look() const {
    if (Late()) throw std::string("TcpCommunicator: the peer does not answer.");
#ifndef _WIN32
    if (unreachable(mSocketFd)) throw std::string("TcpCommunicator: the peer cannot be reached any more.");
#endif
}

bool TcpCommunicator::PeerClosed() const {
#ifndef _WIN32
    if (mSocketFd >= 0 && unreachable(mSocketFd)) return true;
#endif
    return Communicator::PeerClosed();
}

size_t TcpCommunicator::Read(char *buffer, size_t size) {
    constexpr size_t kReadAhead = 64 * 1024;
    Flush();
    size_t received = 0;
    while (received < size) {
        if (mInboundHead < mInboundTail) {
            const size_t chunk = std::min(size - received, mInboundTail - mInboundHead);
            memcpy(buffer + received, mInbound.data() + mInboundHead, chunk);
            mInboundHead += chunk;
            received += chunk;
            continue;
        }
        size_t result;
        if (mBuffered && size - received < kReadAhead) {
            // Requests start with a NUL-terminated name and short headers;
            // reading ahead avoids one system call per byte.
            if (mInbound.empty()) mInbound.resize(kReadAhead);
            result = Receive(mInbound.data(), mInbound.size());
            mInboundHead = 0;
            mInboundTail = result;
        } else {
            result = Receive(buffer + received, size - received);
            received += result;
        }
        if (result == 0) return received;
    }
    return received;
}

size_t TcpCommunicator::Write(const char *buffer, size_t size) {
    constexpr size_t kCoalesceLimit = 64 * 1024;
    if (!mBuffered) {
        WriteFully(buffer, size);
        return size;
    }
    if (mPending.size() + size <= kCoalesceLimit) {
        mPending.insert(mPending.end(), buffer, buffer + size);
        return size;
    }
    Flush();
    WriteFully(buffer, size);
    return size;
}

void TcpCommunicator::WriteFully(const char *buffer, size_t size) {
    size_t sent = 0;
    while (sent < size) {
        LimitWait();
#ifndef _WIN32
#ifdef __linux__
        const ssize_t result = syscall(SYS_sendto, mSocketFd, buffer + sent, size - sent, MSG_NOSIGNAL, nullptr, 0);
#elif defined(MSG_NOSIGNAL)
        const ssize_t result = sendto(mSocketFd, buffer + sent, size - sent, MSG_NOSIGNAL, nullptr, 0);
#else
        const ssize_t result = sendto(mSocketFd, buffer + sent, size - sent, 0, nullptr, 0);
#endif
        if (result < 0 && errno == EINTR) continue;
        if (result < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            Look();
            continue;
        }
        if (result < 0)
            throw "TcpCommunicator: Send failed: " + std::string(strerror(errno)) + ".";
#else
        const int chunk = static_cast<int>(std::min(
            size - sent, static_cast<size_t>(std::numeric_limits<int>::max())));
        const int result = send(mSocketFd, buffer + sent, chunk, 0);
        if (result == SOCKET_ERROR) throw std::string("TcpCommunicator: Send failed.");
#endif
        if (result == 0) throw std::string("TcpCommunicator: Send made no progress.");
        sent += static_cast<size_t>(result);
    }
}

void TcpCommunicator::Sync() { Flush(); }

#ifndef GVIRTUS_TCP_NO_PLUGIN_FACTORY
extern "C" std::shared_ptr <TcpCommunicator> create_communicator(
        std::shared_ptr <gvirtus::communicators::Endpoint> end) {
    std::string arg =
            "tcp://" +
            std::dynamic_pointer_cast<gvirtus::communicators::Endpoint_Tcp>(end) ->address() +
            ":" +
            std::to_string(std::dynamic_pointer_cast<gvirtus::communicators::Endpoint_Tcp>(end)->port());
    return std::make_shared<TcpCommunicator>(arg);
}
#endif
