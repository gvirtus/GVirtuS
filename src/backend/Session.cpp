#include "Session.h"

#include <gvirtus/backend/Descriptor.h>
#include <gvirtus/backend/Streaming.h>
#include <gvirtus/backend/Transfer.h>
#include <gvirtus/common/ClientFunctions.h>
#include <gvirtus/common/HostPlaces.h>
#include <gvirtus/common/Session.h>
#include <gvirtus/common/Wire.h>

#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <ext/stdio_filebuf.h>
#include <iostream>
#include <thread>
#include <utility>

using gvirtus::backend::receive_descriptor;
using gvirtus::backend::same_user;
using gvirtus::backend::send_descriptor;
using gvirtus::backend::Session;
using gvirtus::backend::Streaming;
using gvirtus::backend::Transfer;
using gvirtus::common::ReplyHeader;
using gvirtus::common::RequestHeader;
using gvirtus::communicators::Buffer;
using gvirtus::communicators::Communicator;
using gvirtus::communicators::Result;

namespace {

constexpr size_t kMaxRoutineName = 512;
constexpr int kPatience = 15;  // seconds, for the first request of a connection
constexpr size_t kStrangers = 64;  // connections of a session that are not authenticated yet
// A program that copies at each step leaves the server alone for less than this between two steps.
constexpr std::chrono::microseconds kSpin{1000};
constexpr std::chrono::seconds kGrace{1};  // that an honest client needs at most, even on a busy machine
constexpr size_t kSessionRequest = 1024;   // bytes
constexpr std::uint64_t kLargestRequest = std::uint64_t{1} << 40;  // what a machine could hold
int crash_log = STDERR_FILENO;  // standard error of the server

/** Reads a request header and name; false at an orderly end of stream. */
bool read_request(Communicator &client, RequestHeader &header, std::string &name) {
    auto *bytes = reinterpret_cast<char *>(&header);
    const size_t count = client.Read(bytes, sizeof(header));
    if (count == 0) return false;
    if (count != sizeof(header)) throw std::string("connection closed in the middle of a request");
    if (!header.Valid()) throw std::string("not a GVirtuS client, or a different version");
    if (header.nameLength == 0 || header.nameLength > kMaxRoutineName)
        throw std::string("malformed request: routine name");
    name.resize(header.nameLength);
    client.ReadExact(&name[0], name.size());
    return true;
}

/**
 * What kernels print, and what the driver reports about failed assertions, goes to
 * the standard output and error of the process that owns the device. Here they
 * are files in memory, whose new content travels with the next reply.
 */
class Console {
 public:
    void Capture() {
        if (mFiles[0] >= 0) return;
        // The log of the backend keeps its destination.
        crash_log = dup(STDERR_FILENO);
        static __gnu_cxx::stdio_filebuf<char> log(crash_log, std::ios::out);
        std::cerr.rdbuf(&log);
        fflush(stdout);
        for (int i = 0; i < 2; i++) {
            mFiles[i] = memfd_create("gvirtus-console", MFD_CLOEXEC);
            if (mFiles[i] >= 0) dup2(mFiles[i], STDOUT_FILENO + i);
        }
        setvbuf(stdout, nullptr, _IOFBF, 65536);
    }
    std::string Take(int i) {
        std::string text;
        if (mFiles[i] < 0) return text;
        if (i == 0) fflush(stdout);
        if (lseek(mFiles[i], 0, SEEK_CUR) <= mTaken[i].load()) return text;
        std::lock_guard<std::mutex> lock(mMutex);
        const off_t end = lseek(mFiles[i], 0, SEEK_CUR), start = mTaken[i];
        if (end <= start) return text;
        text.resize(std::min<off_t>(end - start, 1 << 30));
        const ssize_t count = pread(mFiles[i], &text[0], text.size(), start);
        text.resize(count < 0 ? 0 : count);
        mTaken[i] = start + static_cast<off_t>(text.size());
        fallocate(mFiles[i], FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, start, text.size());
        return text;
    }

 private:
    int mFiles[2] = {-1, -1};
    std::atomic<off_t> mTaken[2] = {{0}, {0}};
    std::mutex mMutex;
} console;

/** The request that this thread is executing, for the report of a crash. */
thread_local char current_routine[128] = "";

/** A line of the report of a crash. Only what is safe in a signal handler: no allocation, no locks, no printf(). */
class CrashLine {
 public:
    CrashLine &operator<<(const char *text) {
        while (*text != 0 && mLength < sizeof(mText) - 1) mText[mLength++] = *text++;
        return *this;
    }
    CrashLine &Number(std::uint64_t value, unsigned base = 10) {
        char digits[24];
        int i = sizeof(digits) - 1;
        digits[i] = 0;
        do digits[--i] = "0123456789abcdef"[value % base];
        while ((value /= base) != 0);
        return *this << (base == 16 ? "0x" : "") << digits + i;
    }
    void Write() {
        mText[mLength++] = '\n';
        if (write(crash_log, mText, mLength) < 0) return;
    }

 private:
    char mText[512];
    size_t mLength = 0;
};

const char *name_of(int signal_number) {
    switch (signal_number) {
        case SIGSEGV: return "SIGSEGV";
        case SIGBUS: return "SIGBUS";
        case SIGFPE: return "SIGFPE";
        case SIGILL: return "SIGILL";
        case SIGABRT: return "SIGABRT";
        default: return "signal";
    }
}

std::atomic<int> reporting{0};  // the thread that writes the report

void crashed(int signal_number, siginfo_t *info, void *) {
    const int thread = static_cast<int>(syscall(SYS_gettid));
    int nobody = 0;
    if (!reporting.compare_exchange_strong(nobody, thread) && nobody != thread)
        for (;;) pause();  // often the threads of a session crash together: the first one ends the process
    if (nobody == 0) {
        CrashLine line;
        line << "GVirtuS backend: session crashed in " << current_routine << ": " << name_of(signal_number);
        if (info->si_code > 0)
            line << " at address ", line.Number(reinterpret_cast<std::uintptr_t>(info->si_addr), 16) << ", code ",
                line.Number(info->si_code);
        else if (info->si_pid != getpid())
            line << " sent by process ", line.Number(info->si_pid);
        line << ", process ", line.Number(getpid()) << ", thread ", line.Number(thread).Write();
        void *frames[48];
        backtrace_symbols_fd(frames, backtrace(frames, 48), crash_log);
    }
    signal(signal_number, SIG_DFL);
    raise(signal_number);
}

/** An exception that nobody catches says why only to the standard error, which here is not the one of the server. */
[[noreturn]] void uncaught() {
    CrashLine line;
    line << "GVirtuS backend: uncaught exception in " << current_routine << ": ";
    try {
        if (std::current_exception() != nullptr) throw;
        line << "none";
    } catch (const std::string &e) {
        line << e.c_str();
    } catch (const char *e) {
        line << e;
    } catch (const std::exception &e) {
        line << e.what();
    } catch (...) {
        line << "of another type";
    }
    line.Write();
    abort();
}

void report_crashes() {
    void *frame;
    backtrace(&frame, 1);  // loads what it needs now, not in the handler
    struct sigaction action {};
    action.sa_sigaction = crashed;
    action.sa_flags = SA_SIGINFO;
    sigemptyset(&action.sa_mask);
    for (int number : {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT}) sigaction(number, &action, nullptr);
    std::set_terminate(uncaught);
}

void send_reply(Communicator &client, Result &result, int deferred, double seconds) {
    const auto buffer = result.GetOutputBuffer();
    const std::string output = console.Take(0), errors = console.Take(1);
    ReplyHeader header{result.GetExitCode(), deferred, seconds, buffer == nullptr ? 0 : buffer->GetBufferSize(),
                       static_cast<std::uint32_t>(output.size()), static_cast<std::uint32_t>(errors.size()), 0, 0};
    header.Seal();
    client.Write(reinterpret_cast<const char *>(&header), sizeof(header));
    if (!output.empty()) client.Write(output.data(), output.size());
    if (!errors.empty()) client.Write(errors.data(), errors.size());
    if (header.payload > 0) client.Write(buffer->GetBuffer(), header.payload);
    client.Sync();
}

socklen_t session_address(sockaddr_un &address, int server_pid, const std::string &id) {
    // Linux abstract namespace: nothing to clean up. Every user of the machine can see and open it: see same_user().
    const std::string name = "gvirtus/" + std::to_string(server_pid) + "/" + id;
    memset(&address, 0, sizeof(address));
    address.sun_family = AF_UNIX;
    if (name.size() + 1 > sizeof(address.sun_path)) throw std::string("session id too long");
    memcpy(address.sun_path + 1, name.data(), name.size());
    return static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + name.size());
}

/** The name of a session, as sent by someone who is not authenticated. */
std::string session_id(Buffer &request) {
    const char *text = request.AssignString();
    const std::string id = text == nullptr ? "" : text;
    if (id.empty() || id.find_first_not_of("0123456789abcdef-") != std::string::npos)
        throw std::string("malformed session request");
    return id;
}

void reply_session(Communicator &client, std::uint16_t port, bool fresh) {
    const bool lanes = Streaming::Routines().count(gvirtus::common::kLaneRoutine) != 0;
    const gvirtus::common::SessionReply reply{gvirtus::common::kSessionVersion, port,
                                              lanes ? gvirtus::common::kLanesLimit : 0, fresh};
    // Sent in clear: what the kernels printed must wait for the next reply.
    ReplyHeader header{0, 0, 0, sizeof(reply), 0, 0, 0, 0};
    header.Seal();
    client.Write(reinterpret_cast<const char *>(&header), sizeof(header));
    client.Write(reinterpret_cast<const char *>(&reply), sizeof(reply));
    client.Sync();
}
}  // namespace

void Session::Run(std::unique_ptr<Communicator> client) {
    console.Capture();
    report_crashes();
    std::thread([this] { Watch(); }).detach();
    Serve(std::shared_ptr<Communicator>(std::move(client)), Stage::First);
    std::unique_lock<std::mutex> lock(mMutex);
    mIdle.wait(lock, [this] { return mActive == 0; });
}

void Session::Watch() {
    // A kernel that never ends, for example because it waits for the host, would
    // otherwise keep the device busy after its program was killed.
    constexpr int kGrace = 5;  // seconds, for requests that are about to end
    for (int gone = 0; gone < kGrace;) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        std::lock_guard<std::mutex> lock(mMutex);
        mConnections.remove_if([](const std::weak_ptr<Communicator> &c) { return c.expired(); });
        bool alive = mConnections.empty();  // between two connections, or ending
        for (const auto &connection : mConnections)
            if (const auto client = connection.lock(); client != nullptr && !client->PeerClosed()) alive = true;
        // The end of a connection comes after the content that was sent before. A lane does not read it while it waits
        // for the request of a copy, and that can only come from a connection that is not a lane.
        if (mActive > 0 && mActive == mLanes && Transfer::Waiting() > 0) alive = false;
        gone = alive ? 0 : gone + 1;
    }
    LOG4CPLUS_WARN(mLogger, "[Process " << getpid() << "] The client has gone during a request: session closed");
    _exit(EXIT_FAILURE);
}

void Session::Forget(const std::shared_ptr<Communicator> &connection) {
    const auto same = [&](const std::weak_ptr<Communicator> &c) { return c.expired() || c.lock() == connection; };
    std::lock_guard<std::mutex> lock(mMutex);
    mConnections.remove_if(same);
    mStrangers.remove_if(same);
    mRoom.notify_all();
}

void Session::Spawn(std::shared_ptr<Communicator> client, Stage stage) {
    {
        std::unique_lock<std::mutex> lock(mMutex);
        const auto room = [this] { return mStrangers.size() < kStrangers; };
        if (!mRoom.wait_for(lock, kGrace, room)) {
            const auto oldest = mStrangers.front().lock();
            if (oldest != nullptr && oldest->NativeHandle() >= 0) {
                shutdown(oldest->NativeHandle(), SHUT_RDWR);  // its thread does the rest
                mStrangers.pop_front();
            } else {
                mRoom.wait(lock, room);  // not for long: see kPatience
            }
        }
        mStrangers.push_back(client);
    }
    try {
        std::thread([this, client, stage] { Serve(client, stage); }).detach();
    } catch (...) {
        Forget(client);
        throw;
    }
}

void Session::AcceptDescriptors(int socket) {
    for (;;) {
        const int peer = accept4(socket, nullptr, nullptr, SOCK_CLOEXEC);
        if (peer < 0) {
            if (errno == EINTR) continue;
            if (errno == EBADF || errno == EINVAL) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));  // for example EMFILE: transient
            continue;
        }
        const timeval limit{1, 0};
        setsockopt(peer, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
        const int fd = same_user(peer) ? receive_descriptor(peer) : -1;
        close(peer);
        if (fd < 0) continue;
        try {
            Spawn(std::shared_ptr<Communicator>(mListener.Adopt(fd)), Stage::Handed);
        } catch (const std::string &e) {
            LOG4CPLUS_ERROR(mLogger, "[Process " << getpid() << "] " << e);
        } catch (const std::exception &e) {
            LOG4CPLUS_ERROR(mLogger, "[Process " << getpid() << "] " << e.what());
        }
    }
}

bool Session::Join(Communicator &client, const std::string &id, std::uint16_t &port) {
    port = 0;
    if (client.NativeHandle() < 0) {
        mSibling = mListener.SessionListener(port);
        if (mSibling == nullptr) return false;
        std::thread([this] {
            for (;;) {
                std::string error;
                try {
                    Spawn(std::shared_ptr<Communicator>(
                        const_cast<Communicator *>(mSibling->Accept())), Stage::Sibling);
                    continue;
                } catch (const std::string &e) {
                    error = e;
                } catch (const std::exception &e) {
                    error = e.what();
                }
                LOG4CPLUS_WARN(mLogger, "[Process " << getpid() << "] " << error);
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }).detach();
        return false;
    }

    sockaddr_un address;
    const socklen_t length = session_address(address, mServerPid, id);
    const int out = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    bool joined = out >= 0 && connect(out, reinterpret_cast<sockaddr *>(&address), length) == 0;
    const bool full = out >= 0 && !joined && errno == EAGAIN;  // the session exists, and its queue has no room
    if (out >= 0) fcntl(out, F_SETFL, fcntl(out, F_GETFL) & ~O_NONBLOCK);
    if (full) {
        const timeval limit{kPatience, 0};
        setsockopt(out, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof(limit));
        joined = connect(out, reinterpret_cast<sockaddr *>(&address), length) == 0;
    }
    if (joined) {
        const bool sent = same_user(out) && send_descriptor(out, client.NativeHandle());
        close(out);
        if (sent) {
            client.StopListening();  // drops this copy without a shutdown()
            return true;
        }
        throw std::string("cannot hand the connection over to its session");
    }
    if (out >= 0) close(out);
    // It must not become the session that it waited for: a stranger would have all its time again.
    if (full) throw std::string("its session has ended, or takes no more connections");

    const int in = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (in < 0 || bind(in, reinterpret_cast<sockaddr *>(&address), length) != 0 || listen(in, 64) != 0)
        throw "cannot open the session socket: " + std::string(strerror(errno));
    std::thread([this, in] { AcceptDescriptors(in); }).detach();
    return false;
}

bool Session::Welcome(std::shared_ptr<Communicator> &client, Stage stage) {
    const auto connection = client;  // the one below the protection
    connection->SetPatience(kPatience);
    std::uint16_t port = 0;
    if (stage != Stage::Handed) {
        std::string routine;
        RequestHeader header{};
        if (!read_request(*client, header, routine)) throw std::string("closed before any request");
        if (routine != common::kSessionRoutine || header.payload > kSessionRequest)
            throw std::string("request refused: the peer has not joined a session");
        Buffer request;
        request.Read<char>(client.get(), header.payload);
        const std::string id = session_id(request);
        if (stage == Stage::First) {
            mId = id;
            if (Join(*client, id, port)) return false;
        } else if (id != mId) {
            throw std::string("request for a different session");
        }
    }
    reply_session(*client, port, stage == Stage::First);
    client = mSecurity.Protect(client, true, mId);
    connection->SetPatience(0);
    if (stage == Stage::First) mSettled();
    {
        // Only now does it count: strangers must not keep alive a session whose client has gone.
        std::unique_lock<std::mutex> lock(mMutex);
        // The client may be faster than the first connection. This ends: if that one fails, so does the process.
        if (stage == Stage::First) mOpen = true;
        mOpened.notify_all();
        mOpened.wait(lock, [this] { return mOpen; });
        mStrangers.remove_if([&](const std::weak_ptr<Communicator> &c) { return c.expired() || c.lock() == connection; });
        mRoom.notify_all();
        mConnections.push_back(connection);
        mActive++;
    }
    return true;
}

void Session::Serve(std::shared_ptr<Communicator> client, Stage stage) {
    std::string routine;
    RequestHeader header{};
    int deferred = 0;
    auto input = std::make_shared<Buffer>();
    const std::shared_ptr<Communicator> connection = client;  // the watched one, also below a secure one
    bool welcome = false, failed = true, lane = false;
    try {
        if (!Welcome(client, stage)) return;
        welcome = true;
        connection->SetSpin(kSpin);
        while (read_request(*client, header, routine)) {
            input->Reset();
            if (routine == common::kLostRoutine) throw std::string("the client could not deliver a request");
            const auto &streaming = Streaming::Routines();
            const auto stream = streaming.find(routine);
            if (stream == streaming.end() && header.payload > kLargestRequest)
                throw "malformed request: " + std::to_string(header.payload) + " bytes for " + routine;
            if (stream == streaming.end() && header.payload > 0) input->Read<char>(client.get(), header.payload);
            const bool one_way = (header.flags & RequestHeader::kOneWay) != 0;
            WaitFor(header.after);

            std::shared_ptr<Handler> handler;
            for (auto &candidate : mHandlers)
                if (candidate->obj_ptr()->CanExecute(routine)) {
                    handler = candidate->obj_ptr();
                    break;
                }

            snprintf(current_routine, sizeof(current_routine), "%s", routine.c_str());
            common::client_functions::Answering() = (header.flags & RequestHeader::kAnswering) != 0;
            if (routine == common::kLaneRoutine && !lane) {
                lane = true;
                connection->SetSpin(std::chrono::microseconds(0));  // there are many, used now and then
                std::lock_guard<std::mutex> lock(mMutex);
                mLanes++;
            }
            if (stream != streaming.end()) {
                bool replied = false;
                Streaming call{*client, header.payload, mGeneration.load(), [&](std::uint64_t size) {
                    ReplyHeader answer{0, deferred, 0, size, 0, 0, 0, 0};
                    answer.Seal();
                    client->Write(reinterpret_cast<const char *>(&answer), sizeof(answer));
                    deferred = 0;
                    replied = true;
                }};
                const int code = stream->second(call);
                if (one_way) {
                    if (code != 0) LOG4CPLUS_WARN(mLogger, "[Process " << getpid() << "] " << routine << " failed with code " << code);
                    if (deferred == 0) deferred = code;
                    if (routine == common::kLaneRoutine) break;  // the client has closed it
                    Completed(header.order);
                } else if (!replied) {
                    Result result(code, std::make_shared<Buffer>());
                    send_reply(*client, result, deferred, 0);
                    deferred = 0;
                }
                continue;
            }
            // cudaThreadExit is the old name of cudaDeviceReset.
            for (const char *name : {"DeviceReset", "cudaThreadExit", "CtxDestroy", "PrimaryCtx"})
                if (routine.find(name) != std::string::npos) mGeneration++;
            std::shared_ptr<Result> result;
            const auto start = std::chrono::steady_clock::now();
            if (routine == common::kAddressesRoutine) {
                Avoid(*input);
                result = std::make_shared<Result>(0, std::make_shared<Buffer>());
            } else if (routine == common::kServersRoutine) {
                auto reply = std::make_shared<Buffer>();
                if (mDescribe) mDescribe(*reply);
                result = std::make_shared<Result>(0, reply);
            } else if (handler == nullptr) {
                LOG4CPLUS_ERROR(mLogger, "[Process " << getpid() << "] Unknown routine " << routine);
                result = std::make_shared<Result>(common::kUnknownRoutine, std::make_shared<Buffer>());
            } else {
                // One failing request must not take the whole session down.
                std::string error;
                try {
                    result = handler->Execute(routine, input);
                    if (result == nullptr) error = "handler returned no result";
                } catch (const std::string &e) {
                    error = e;
                } catch (const char *e) {
                    error = e;
                } catch (const std::exception &e) {
                    error = e.what();
                }
                if (!error.empty()) {
                    LOG4CPLUS_ERROR(mLogger, "[Process " << getpid() << "] " << routine << ": " << error);
                    result = std::make_shared<Result>(common::kHandlerFailure, std::make_shared<Buffer>());
                }
            }
            if (one_way) {
                const int code = result->GetExitCode();
                if (code != 0) {
                    LOG4CPLUS_WARN(mLogger, "[Process " << getpid() << "] " << routine << " failed with code " << code);
                    const bool runtime = routine.compare(0, 4, "cuda") == 0 || routine.compare(0, 7, "gvirtus") == 0 ||
                                         (routine.size() > 2 && routine.compare(0, 2, "cu") == 0 && isupper(routine[2]));
                    if (deferred == 0) deferred = runtime || code < 0 ? code : code + common::kForeignError;
                }
                Completed(header.order);
            } else {
                send_reply(*client, *result, deferred,
                           std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
                deferred = 0;
            }
            LOG4CPLUS_DEBUG(mLogger, "[Process " << getpid() << "] " << routine << " -> " << result->GetExitCode());
        }
        failed = false;
    } catch (const std::string &e) {
        LOG4CPLUS_WARN(mLogger, "[Process " << getpid() << "] Connection dropped: " << e);
    } catch (const std::exception &e) {
        LOG4CPLUS_WARN(mLogger, "[Process " << getpid() << "] Connection dropped: " << e.what());
    }
    // A lane carries no request of its own: the one whose content it was moving fails by itself.
    if (welcome && failed && routine != common::kLaneRoutine) Broken();
    Forget(connection);  // before it is closed, because Watch() looks at it
    client->Close();
    if (!welcome) return;
    std::lock_guard<std::mutex> lock(mMutex);
    mActive--;
    if (lane) mLanes--;
    mIdle.notify_all();
}

void Session::Avoid(Buffer &request) {
    constexpr std::uint64_t kSmallest = std::uint64_t{2} << 20;  // the driver does not use less
    const auto page = static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
    const auto count = request.Get<std::uint64_t>();
    if (count > common::kAddressesLimit) throw std::string("malformed list of addresses");
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (std::uint64_t i = 0; i < count; i++) {
        const auto first = std::max(request.Get<std::uint64_t>(), common::kLowAddresses);
        const auto last = request.Get<std::uint64_t>();
        if (first < last) ranges.emplace_back(first, last);
    }
    // The free intervals of this process. The stack grows down in the one below it, where the system places nothing.
    constexpr std::uint64_t kHeap = std::uint64_t{64} << 30;  // left to the heap, which grows up
    std::vector<std::pair<std::uint64_t, std::uint64_t>> room;
    std::ifstream maps("/proc/self/maps");
    std::string line;
    std::uint64_t end = common::kLowAddresses;
    while (std::getline(maps, line)) {
        unsigned long long first, last;
        if (sscanf(line.c_str(), "%llx-%llx", &first, &last) != 2) continue;
        if (first > end && line.find("[stack]") == std::string::npos) room.emplace_back(end, first);
        end = std::max<std::uint64_t>(end, last + (line.find("[heap]") != std::string::npos ? kHeap : 0));
    }
#ifdef MAP_FIXED_NOREPLACE
    constexpr int kExactly = MAP_FIXED_NOREPLACE;
#else
    constexpr int kExactly = 0;
#endif
    for (const auto &[from, to] : room)
        for (const auto &[first, last] : ranges) {
            const auto begin = std::max(from, first / page * page);
            const auto stop = std::min(to, last / page * page);  // the client announces whole pages
            if (begin >= stop || stop - begin < kSmallest) continue;
            // Without memory behind. If it cannot be done the client finds out, when it receives an address.
            void *const wanted = reinterpret_cast<void *>(begin);
            void *const result = mmap(wanted, stop - begin, PROT_NONE,
                                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | kExactly, -1, 0);
            if (result == wanted)
                common::host_places::Reserve(begin, stop);
            else if (result != MAP_FAILED)
                munmap(result, stop - begin);
        }
}

void Session::WaitFor(std::uint64_t order) {
    if (mWatermark.load(std::memory_order_acquire) >= order) return;
    std::unique_lock<std::mutex> lock(mOrderMutex);
    mOrdered.wait(lock, [&] { return mBroken || mWatermark.load() >= order; });
    if (mWatermark.load() < order) throw std::string("an earlier request of the program was lost");
}

void Session::Broken() {
    std::lock_guard<std::mutex> lock(mOrderMutex);
    mBroken = true;
    mOrdered.notify_all();
}

void Session::Completed(std::uint64_t order) {
    std::lock_guard<std::mutex> lock(mOrderMutex);
    std::uint64_t watermark = mWatermark.load();
    if (order == watermark + 1) {
        watermark = order;
        while (!mEarly.empty() && *mEarly.begin() == watermark + 1) {
            watermark++;
            mEarly.erase(mEarly.begin());
        }
        mWatermark.store(watermark, std::memory_order_release);
        mOrdered.notify_all();
    } else {
        mEarly.insert(order);
    }
}
