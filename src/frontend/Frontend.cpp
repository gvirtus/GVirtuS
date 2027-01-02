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
 * @file   Frontend.cpp
 * @author Giuseppe Coviello <giuseppe.coviello@uniparthenope.it>
 * @date   Wed Sep 30 12:57:11 2009
 *
 * @brief
 *
 *
 */

#include <gvirtus/common/Session.h>
#include <gvirtus/common/Wire.h>
#include <gvirtus/communicators/CommunicatorFactory.h>
#include <gvirtus/communicators/EndpointFactory.h>
#include <gvirtus/communicators/Security.h>
#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Frontend.h>
#include <gvirtus/frontend/Threads.h>

#include "Lanes.h"

#include <netinet/in.h>
#include <pthread.h>
#include <strings.h>
#include <sys/socket.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <new>
#include <random>
#include <sstream>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>


using gvirtus::communicators::Buffer;
using gvirtus::communicators::Communicator;
using gvirtus::communicators::CommunicatorFactory;
using gvirtus::communicators::EndpointFactory;
using gvirtus::frontend::Frontend;
namespace common = gvirtus::common;
namespace communicators = gvirtus::communicators;

using std::chrono::steady_clock;

namespace {

std::string env(const char *key) {
    const char *value = getenv(key);
    return value == nullptr ? std::string() : std::string(value);
}

bool enabled(const char *key) {
    const std::string value = env(key);
    return strcasecmp(value.c_str(), "on") == 0 || strcasecmp(value.c_str(), "true") == 0 || value == "1";
}

double seconds_since(steady_clock::time_point start) {
    return std::chrono::duration<double>(steady_clock::now() - start).count();
}

// Same values as log4cplus, which the backend uses. A logging library would start
// threads in the application and touch its standard output.
constexpr int kInfo = 20000, kWarning = 30000, kError = 40000;

/**
 * State shared by the connections of this process. Never destroyed: CUDA
 * applications call the runtime from atexit() handlers and static destructors.
 */
struct Shared {
    std::mutex mutex;
    pid_t owner = getpid();
    std::string session;
    std::uint16_t sessionPort = 0;
    bool joined = false;  // the session exists
    int live = 0;         // connections of threads that have not ended
    Frontend *parked = nullptr;  // the one of a thread that has ended, which keeps the session
    std::atomic<bool> lost{false};
    std::atomic<bool> ending{false};  // the program is in exit(): what a new connection needs may be destroyed
    bool failureReported = false;
    bool statistics = false;
    std::atomic<std::uint64_t> issued{0};
    std::atomic<std::uint64_t> routines{0}, sent{0}, received{0};
    std::atomic<double> sending{0}, receiving{0}, executing{0};
    int logLevel = kWarning;
};

void add(std::atomic<double> &total, double value) {
    double current = total.load();
    while (!total.compare_exchange_weak(current, current + value)) {
    }
}

void dump_statistics();
std::vector<std::shared_ptr<Communicator>> open_lanes(unsigned count);

Shared &shared() {
    static Shared *instance = [] {
        auto *s = new Shared();
        const std::string level = env("GVIRTUS_LOGLEVEL");
        s->logLevel = level.empty() ? kWarning : std::atoi(level.c_str());
        std::random_device random;
        char id[33];
        snprintf(id, sizeof(id), "%08x%08x%08x%08x", random(), random(), random(), random());
        s->session = id;
        s->statistics = enabled("GVIRTUS_DUMP_STATS");
        gvirtus::frontend::lanes::Configure([](unsigned count) {
            std::lock_guard<std::mutex> lock(shared().mutex);
            return open_lanes(count);
        });
        if (s->statistics) atexit(dump_statistics);
#ifndef _WIN32
        pthread_atfork([] { shared().mutex.lock(); }, [] { shared().mutex.unlock(); },
                       [] { new (&shared().mutex) std::mutex(); });
#endif
        return s;
    }();
    return *instance;
}

void log(int level, const std::ostream &message) {
    if (level < shared().logLevel) return;
    const std::string line = std::string("GVirtuS ") + (level >= kError ? "error: " : level >= kWarning ? "warning: " : "info: ") +
                             static_cast<const std::ostringstream &>(message).str() + "\n";
#ifdef __linux__
    if (syscall(SYS_write, STDERR_FILENO, line.data(), line.size()) < 0) return;  // not write(): see SystemCalls.cpp
#else
    if (write(STDERR_FILENO, line.data(), line.size()) < 0) return;
#endif
}

void dump_statistics() {
    Shared &s = shared();
    std::cerr << "[GVIRTUS_STATS] Executed " << s.routines << " routine(s) in " << s.executing << " second(s)\n"
              << "[GVIRTUS_STATS] Sent " << s.sent / (1024 * 1024.0) << " Mb(s) in " << s.sending << " second(s)\n"
              << "[GVIRTUS_STATS] Received " << s.received / (1024 * 1024.0) << " Mb(s) in " << s.receiving
              << " second(s)\n";
}

std::string configuration_path() {
    std::string path = env("GVIRTUS_CONFIG");
    if (!path.empty()) return path;
    const std::string home = env("GVIRTUS_HOME");
    if (!home.empty()) return home + "/etc/properties.json";
    if (access("./properties.json", R_OK) == 0) return "./properties.json";
#ifdef GVIRTUS_HOME
    return std::string(GVIRTUS_HOME) + "/etc/properties.json";
#else
    return "./properties.json";
#endif
}

/** The Frontend of a thread. Its connection is closed when the thread has ended: see Threads.h. */
struct ThreadSlot {
    Frontend *frontend;
    pid_t owner;
};
thread_local ThreadSlot slot{nullptr, 0};

/** The session, and the memory of the device with it, lasts as long as a connection: one must stay. */
bool keep(Frontend *frontend) {
    if (frontend->Stream() == nullptr) return false;
    Shared &s = shared();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (--s.live > 0 || s.parked != nullptr) return false;
    s.parked = frontend;
    return true;
}

/** Not for the first thread, whose connection exit handlers still need. */
void thread_ended(void *) {
    Frontend *const frontend = slot.frontend;
    slot.frontend = nullptr;
    // A forked child shares the socket and must not touch it.
    if (frontend != nullptr && slot.owner == getpid() && !keep(frontend)) delete frontend;
}

/** During exit(), for a thread without a connection: what it needs to open one may have been destroyed. */
Frontend *parked_one() {
    Shared &s = shared();
    if (!s.ending) return nullptr;  // before, the state of CUDA that belongs to the other thread would come with it
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.parked == nullptr || s.owner != getpid()) return nullptr;
    s.live++;
    return std::exchange(s.parked, nullptr);
}
}  // namespace

std::string getEnvVar(std::string const &key) { return env(key.c_str()); }

namespace {
using Library = std::shared_ptr<gvirtus::common::LD_Lib<Communicator, std::shared_ptr<communicators::Endpoint>>>;

/** Presents a connection to the server, in clear, and returns what it answers. */
common::SessionReply join(Communicator &stream, const std::string &session) {
    Buffer request;
    request.AddString(session.c_str());
    request.Add<std::uint32_t>(common::kSessionVersion);
    common::RequestHeader header{};
    header.magic = common::RequestHeader::kMagic;
    header.nameLength = static_cast<std::uint16_t>(strlen(common::kSessionRoutine));
    header.payload = request.GetBufferSize();
    header.Seal();
    common::ReplyHeader answer;
    common::SessionReply reply;
    stream.SetPatience(60);  // also in the queue of a busy server, but not for ever
    try {
        stream.Write(reinterpret_cast<const char *>(&header), sizeof(header));
        stream.Write(common::kSessionRoutine, header.nameLength);
        stream.Write(request.GetBuffer(), request.GetBufferSize());
        stream.Sync();
        stream.ReadExact(reinterpret_cast<char *>(&answer), sizeof(answer));
    } catch (const std::string &e) {
        throw "the server refused the session, or is of another version (this is " +
            std::to_string(common::kSessionVersion) + "): " + e;
    }
    if (!answer.Valid() || answer.payload != sizeof(reply))
        throw std::string("the answer is not of a GVirtuS server of this version");
    if (answer.code != 0) throw std::string("The backend refused the session.");
    stream.ReadExact(reinterpret_cast<char *>(&reply), sizeof(reply));
    if (reply.version != common::kSessionVersion)
        throw "the server speaks version " + std::to_string(reply.version) + " of the protocol, this client version " +
            std::to_string(common::kSessionVersion);
    stream.SetPatience(0);
    return reply;
}

/** True if the server is on this machine: there the memory is the limit, and packing only adds work. */
bool same_machine(const Communicator &stream) {
    sockaddr_storage ends[2] = {};
    for (int i = 0; i < 2; i++) {
        socklen_t length = sizeof(ends[i]);
        auto *address = reinterpret_cast<sockaddr *>(&ends[i]);
        const int fd = stream.NativeHandle();
        if (fd < 0 || (i == 0 ? getsockname : getpeername)(fd, address, &length) != 0) return false;
        if (address->sa_family != AF_INET) return address->sa_family == AF_UNIX;
    }
    const auto *own = reinterpret_cast<sockaddr_in *>(&ends[0]), *other = reinterpret_cast<sockaddr_in *>(&ends[1]);
    return own->sin_addr.s_addr == other->sin_addr.s_addr;
}

/** Opens one more connection of this process, and protects it as the configuration says. */
std::shared_ptr<Communicator> connect(Library *keep) {
    Shared &s = shared();
    const std::string path = configuration_path();
    log(kInfo, std::ostringstream() << "Configuration: " << path);
    auto endpoint = EndpointFactory::get_endpoint(path);
    const std::string address = env("GVIRTUS_BACKEND");  // host:port, instead of the configured one
    if (const auto colon = address.rfind(':'); colon != std::string::npos) {
        const std::string host = address.substr(0, colon), port = address.substr(colon + 1);
        if (auto tcp = std::dynamic_pointer_cast<communicators::Endpoint_Tcp>(endpoint)) tcp->address(host).port(port);
        if (auto rdma = std::dynamic_pointer_cast<communicators::Endpoint_Rdma>(endpoint)) rdma->address(host).port(port);
    }
    const auto security = communicators::Security::Load(path);
    if (s.sessionPort != 0)
        if (auto rdma = std::dynamic_pointer_cast<communicators::Endpoint_Rdma>(endpoint))
            rdma->port(std::to_string(s.sessionPort));
    Library library = CommunicatorFactory::get_communicator(endpoint);
    std::shared_ptr<Communicator> stream(library, library->obj_ptr().get());  // keeps the library too

    // A listener for a transport of this kind is replaced after every client (see Process.cpp), so a
    // refused connection is part of normal operation there.
    const int attempts = endpoint->protocol() == "tcp" ? 1 : 100;
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    for (int attempt = 1;; attempt++) {
        try {
            stream->Connect();
            break;
        } catch (const std::string &) {
            if (attempt >= attempts || std::chrono::steady_clock::now() > limit) throw;
            std::this_thread::sleep_for(std::chrono::milliseconds(10 + (getpid() + attempt * 7) % 40));
        }
    }
    const common::SessionReply reply = join(*stream, s.session);
    if (reply.fresh != 0 && s.joined)
        throw std::string("the session of this program has ended on the server, with the content of its device memory");
    if (!s.joined) s.joined = true;  // not written by the lanes, which are opened together
    if (s.sessionPort == 0) s.sessionPort = static_cast<std::uint16_t>(reply.port);
    // One RDMA connection fills the network until the processor has to decrypt, or to copy what no longer fits in its
    // cache. The others need more processors from a smaller size. Measured: docs/performance.md.
    const bool encrypted = security.mode == communicators::Security::Mode::Encrypt;
    const std::string &protocol = endpoint->protocol();
    const size_t least = encrypted ? 4 : protocol == "ib" ? 32 : protocol == "ucx" ? 8 : 4;
    // Packing takes more processors than copying: see docs/data-flow.md.
    const bool pack = !same_machine(*stream);
    const unsigned best = encrypted || (pack && protocol != "ib") ? 8 : pack ? 6 : 4;
    // Lanes take 50 ms to open with RDMA, and then spare 4 to 15 ms in 128 MiB. Elsewhere they repay it much sooner.
    const size_t before = protocol == "ib" && !encrypted ? size_t{512} << 20 : 0;
    gvirtus::frontend::lanes::SetLimit(reply.lanes, best, least << 20, pack, before);
    if (keep != nullptr) *keep = library;
    return security.Protect(stream, false, s.session);
}

/** What kernels, and libraries on the server, printed: it comes with any reply. */
void print_texts(Communicator &stream, const common::ReplyHeader &header) {
    for (const auto &text : {std::make_pair(header.output, stdout), std::make_pair(header.errors, stderr)}) {
        if (text.first == 0) continue;
        std::string content(text.first, '\0');
        stream.ReadExact(&content[0], content.size());
        fwrite(content.data(), 1, content.size(), text.second);
    }
}

/**
 * Tells the server which addresses this process uses. Client and server are similar processes, and the driver places
 * device memory where the server has room, which may be where the client has memory of its own: then no address says
 * any more on which side it is. Around them it asks for room, for what the program will allocate later.
 */
void announce_addresses(Communicator &stream) {
    constexpr std::uint64_t kRoom = std::uint64_t{1} << 40;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> used;
    if (FILE *maps = fopen("/proc/self/maps", "re"); maps != nullptr) {  // in order of address
        char line[512];
        bool start = true;  // of a line: a long name takes several pieces
        while (fgets(line, sizeof(line), maps) != nullptr) {
            unsigned long long first, last;
            if (start && sscanf(line, "%llx-%llx", &first, &last) == 2 && first >= common::kLowAddresses) {
                first = std::max<std::uint64_t>(first - kRoom, common::kLowAddresses);
                last = last + kRoom < last ? last : last + kRoom;
                if (!used.empty() && first <= used.back().second) used.back().second = last;
                else used.emplace_back(first, last);
            }
            start = strchr(line, '\n') != nullptr;
        }
        fclose(maps);
    }
    if (used.empty() || used.size() > common::kAddressesLimit) return;
    Buffer request;
    request.Add<std::uint64_t>(used.size());
    for (const auto &[first, last] : used) {
        request.Add<std::uint64_t>(first);
        request.Add<std::uint64_t>(last);
    }
    common::RequestHeader header{};
    header.magic = common::RequestHeader::kMagic;
    header.nameLength = static_cast<std::uint16_t>(strlen(common::kAddressesRoutine));
    header.payload = request.GetBufferSize();
    header.Seal();
    stream.Write(reinterpret_cast<const char *>(&header), sizeof(header));
    stream.Write(common::kAddressesRoutine, header.nameLength);
    stream.Write(request.GetBuffer(), request.GetBufferSize());
    stream.Sync();
    common::ReplyHeader answer;
    stream.ReadExact(reinterpret_cast<char *>(&answer), sizeof(answer));
    if (!answer.Valid() || answer.payload != 0) throw std::string("unexpected answer of the server");
    print_texts(stream, answer);
}

/** A further connection, used for one purpose: the routine has no arguments and no reply. */
std::shared_ptr<Communicator> open(const char *routine) {
    const auto stream = connect(nullptr);
    common::RequestHeader header{};
    header.magic = common::RequestHeader::kMagic;
    header.nameLength = static_cast<std::uint16_t>(strlen(routine));
    header.flags = common::RequestHeader::kOneWay;
    header.Seal();
    stream->Write(reinterpret_cast<const char *>(&header), sizeof(header));
    stream->Write(routine, header.nameLength);
    stream->Sync();
    return stream;
}

/**
 * All at the same time: each needs several round trips, and with RDMA buffers that the adapter must know, 12 ms for each
 * lane. The caller holds the lock of the shared state, which the session has filled already: here it is only read.
 */
std::vector<std::shared_ptr<Communicator>> open_lanes(unsigned count) {
    std::vector<std::shared_ptr<Communicator>> lanes(count);
    std::mutex mutex;
    std::string error;
    auto open_one = [&](unsigned i) {
        std::string why;
        try {
            lanes[i] = open(common::kLaneRoutine);
            return;
        } catch (const std::string &e) {
            why = e;
        } catch (const std::exception &e) {
            why = e.what();
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (error.empty()) error = why.empty() ? "unknown error" : why;
    };
    sigset_t all, previous;  // the signals of the program are for its threads
    sigfillset(&all);
    for (int fault : {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT}) sigdelset(&all, fault);
    std::vector<std::thread> others;
    others.reserve(count);
    pthread_sigmask(SIG_SETMASK, &all, &previous);
    unsigned next = 1;
    try {
        for (; next < count; next++) others.emplace_back(open_one, next);
    } catch (const std::system_error &) {  // no more threads: the rest one after the other
    }
    pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    if (count > 0) open_one(0);
    for (; next < count; next++) open_one(next);
    for (std::thread &other : others) other.join();
    if (!error.empty()) throw error;
    return lanes;
}
}  // namespace

void Frontend::Count(size_t bytes, double seconds, bool sent) {
    Shared &s = shared();
    if (!s.statistics) return;
    (sent ? s.sent : s.received) += bytes;
    add(sent ? s.sending : s.receiving, seconds);
}

void Frontend::Init(Communicator *) {
    mpInputBuffer = std::make_shared<Buffer>();
    mpOutputBuffer = std::make_shared<Buffer>();
    mpLaunchBuffer = std::make_shared<Buffer>();
    mExitCode = common::kTransportFailure;
    mpInitialized = false;
    mStream.reset();

    Shared &s = shared();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.owner != getpid()) {
        // After a fork() this is a different client, with its own session.
        s.owner = getpid();
        s.session = s.session.substr(0, s.session.find('-')) + "-" + std::to_string(getpid());
        s.joined = s.lost = false;
        s.parked = nullptr;
        s.live = 0;
        s.sessionPort = 0;
        s.issued = 0;
    }

    std::string failure;
    try {
        const bool first = !s.joined;
        mStream = connect(&_communicator);
        // Before any other request, also of other threads: they wait for the mutex to connect.
        if (first) announce_addresses(*mStream);
        mpInitialized = true;
        s.live++;
        // After the first connection, hence called before the destructors of all that it used.
        static std::once_flag once;
        std::call_once(once, [] { atexit([] { shared().ending = true; }); });
    } catch (const std::string &e) {
        failure = e;
    } catch (const std::exception &e) {
        failure = std::string("cannot connect: ") + e.what();
    }
    if (!failure.empty()) {
        // The application sees a CUDA initialisation error and decides what to
        // do: many programs fall back to the CPU. Never exit() on its behalf.
        if (!s.failureReported) log(kError, std::ostringstream() << failure);
        s.failureReported = true;
        mpInitialized = false;
    }
    mExitCode = mpInitialized ? 0 : common::kTransportFailure;
}

Frontend::~Frontend() {
    if (mStream != nullptr) mStream->Close();
}

Frontend *Frontend::GetFrontend(Communicator *c) {
    if (slot.frontend != nullptr && slot.owner == getpid()) return slot.frontend;
    const NotCancelled whole;
    // Either the first use in this thread or a forked child, whose inherited
    // object refers to the connection of the parent and is abandoned on purpose.
    auto *frontend = parked_one();
    const bool made = frontend == nullptr;
    if (made) frontend = new Frontend();
    slot.frontend = frontend;
    slot.owner = getpid();
    AtThreadEnd(thread_ended, nullptr);
    if (made) frontend->Init(c);
    return frontend;
}

Communicator *Frontend::Stream() { return mStream.get(); }

int &Frontend::CurrentDevice() {
    static thread_local int device = -1;
    return device;
}

bool &Frontend::Unordered() {
    static thread_local bool unordered = false;
    return unordered;
}

void *&Frontend::CurrentContext() {
    static thread_local void *context = UnknownContext();
    return context;
}

Frontend::Covered &Frontend::CoveredContexts() {
    static thread_local Covered covered{};  // without a destructor: used until the end of the process
    return covered;
}

namespace {
std::atomic<int> unreported_errors{0};
void report_errors() {
    if (unreported_errors > 0)
        log(kWarning, std::ostringstream() << "the program ends without having been told that an asynchronous call failed: "
                                              "its results may be wrong. See the log of the backend");
}
}  // namespace

int Frontend::TakeDeferredError() {
    const int error = mDeferred;
    if (error != 0) unreported_errors--;
    mDeferred = 0;
    return error;
}

void Frontend::Fail(const char *routine, const std::string &reason) {
    // The stream is out of step; every later call must fail as well.
    log(kError, std::ostringstream() << routine << ": " << reason);
    mpInitialized = false;
    mExitCode = common::kTransportFailure;
    mpOutputBuffer->Reset();
}

namespace {
std::atomic<unsigned long> activity{1};
}
unsigned long Frontend::Activity() { return activity; }

bool Frontend::Send(const char *routine, const Buffer &input, const std::vector<External> &externals, bool one_way) {
    mExitCode = common::kTransportFailure;
    if (!mpInitialized) return false;
    const ManagedMemory::Transport transport;
    if (strncmp(routine, "gvirtusHost", 11) != 0) activity++;  // the others only move memory, or ask for functions
    Shared &s = shared();
    auto *communicator = Stream();
    try {
        const auto start = steady_clock::now();
        common::RequestHeader header{};
        header.magic = common::RequestHeader::kMagic;
        header.nameLength = static_cast<std::uint16_t>(strlen(routine));
        header.payload = input.GetBufferSize();
        for (const External &e : externals) header.payload += e.size;
        if (one_way) {
            header.flags = common::RequestHeader::kOneWay;
            header.after = s.issued.fetch_add(1);
            header.order = header.after + 1;
        } else {
            header.after = Unordered() ? 0 : s.issued.load();
        }
        if (Unordered()) header.flags |= common::RequestHeader::kAnswering;
        header.Seal();
        communicator->Write(reinterpret_cast<const char *>(&header), sizeof(header));
        communicator->Write(routine, header.nameLength);
        const char *content = input.GetBuffer();
        size_t offset = 0;
        for (const External &e : externals) {
            communicator->Write(content + offset, e.offset - offset);
            communicator->Write(static_cast<const char *>(e.data), e.size);
            offset = e.offset;
        }
        communicator->Write(content + offset, input.GetBufferSize() - offset);
        communicator->Sync();
        if (s.statistics) {
            add(s.sending, seconds_since(start));
            s.routines++;
            s.sent += header.payload;
        }
        if (one_way) mExitCode = 0;
        return true;
    } catch (const std::string &e) {
        Fail(routine, e);
        if (one_way) Lost();
        return false;
    }
}

void Frontend::Lost() {
    Shared &s = shared();
    Stream()->Close();
    if (s.ending || s.lost.exchange(true)) return;  // at the end every connection closes, and the session with them
    try {
        std::lock_guard<std::mutex> lock(s.mutex);
        open(common::kLostRoutine)->Close();
    } catch (const std::string &e) {
        // Then the server is gone, or out of reach, and the other connections find out by themselves.
        log(kInfo, std::ostringstream() << "the session was not told of a lost request: " << e);
    }
}

bool Frontend::ReceiveHeader(const char *routine, size_t &payload) {
    const ManagedMemory::Transport transport;
    try {
        common::ReplyHeader header;
        Stream()->ReadExact(reinterpret_cast<char *>(&header), sizeof(header));
        if (!header.Valid()) throw std::string("the reply is out of step");
        mExitCode = header.code;
        if (header.deferred != 0 && mDeferred == 0) {
            mDeferred = header.deferred;
            unreported_errors++;
            static std::once_flag once;
            std::call_once(once, [] { atexit(report_errors); });
        }
        payload = header.payload;
        print_texts(*Stream(), header);
        Shared &s = shared();
        if (s.statistics) {
            add(s.executing, header.seconds);
            s.received += payload;
        }
    } catch (const std::string &e) {
        Fail(routine, e);
        return false;
    }
    if (mExitCode == common::kUnknownRoutine)
        log(kWarning, std::ostringstream() << routine << " is not supported by the backend");
    return true;
}

bool Frontend::ReceivePayload(const char *routine, size_t payload) {
    const ManagedMemory::Transport transport;
    try {
        mpOutputBuffer->Reset();
        if (payload > 0) mpOutputBuffer->Read<char>(Stream(), payload);
        return true;
    } catch (const std::string &e) {
        Fail(routine, e);
        return false;
    }
}

void Frontend::Execute(const char *routine, const Buffer *input_buffer) {
    static const std::vector<External> none;
    size_t payload = 0;
    mpOutputBuffer->Reset();
    if (Send(routine, input_buffer == nullptr ? *mpInputBuffer : *input_buffer, none, false) &&
        ReceiveHeader(routine, payload))
        ReceivePayload(routine, payload);
}

void Frontend::Prepare() { mpInputBuffer->Reset(); }

void Frontend::Warn(const std::string &message) { log(kWarning, std::ostringstream() << message); }
