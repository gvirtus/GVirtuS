/**
 * Byte stream over UCX, which chooses the path between two processes: InfiniBand, RoCE, shared memory or TCP.
 *
 * The content passes through buffers of the connection. UCX could take it from the memory of the program, but it would
 * ask the adapter to write there too, which the system refuses for pages that are protected: those of shared memory, and
 * of files that the program maps to read them.
 *
 * What is written becomes messages with the same tag, which arrive in order; an empty one is the end of the stream. Each
 * connection has a worker, used by one thread at a time.
 */
#include <gvirtus/communicators/Communicator.h>
#include <gvirtus/communicators/Endpoint_Rdma.h>

#include <dirent.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <ucp/api/ucp.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using gvirtus::communicators::Communicator;

namespace {
constexpr ucp_tag_t kTag = 0x47560001, kWholeTag = ~ucp_tag_t{0};
constexpr size_t kPiece = size_t{1} << 20;  // the largest message
constexpr size_t kInFlight = 8;
constexpr int kLook = 2;        // seconds; UCX itself probes the peer, when it runs: see CommunicatorFactory.h
constexpr int kFarewell = 5;    // seconds, to deliver what was written before the end
constexpr int kAftermath = 2;   // seconds, for UCX to end the requests of a connection that is closed

using Clock = std::chrono::steady_clock;

[[noreturn]] void fail(const std::string &what, ucs_status_t status) {
    throw "UcxCommunicator: " + what + ": " + ucs_status_string(status) + ".";
}
void check(const std::string &what, ucs_status_t status) {
    if (status != UCS_OK) fail(what, status);
}

/** One for each process, never destroyed: threads may still use it at the end of the program. */
ucp_context_h context() {
    static std::mutex mutex;
    static ucp_context_h instance = nullptr;
    static pid_t owner = 0;
    std::lock_guard<std::mutex> lock(mutex);
    if (instance != nullptr && owner == getpid()) return instance;
    ucp_config_t *config = nullptr;
    check("ucp_config_read", ucp_config_read(nullptr, nullptr, &config));
    // The variables of UCX are also for the program, whose MPI may use it: gvirtus-run sets these, and not for us.
    ucp_config_modify(config, "RNDV_THRESH", "auto");
    ucp_config_modify(config, "RCACHE_ENABLE", "try");
    ucp_params_t parameters{};
    parameters.field_mask = UCP_PARAM_FIELD_FEATURES | UCP_PARAM_FIELD_MT_WORKERS_SHARED;
    parameters.features = UCP_FEATURE_TAG | UCP_FEATURE_WAKEUP;
    parameters.mt_workers_shared = 1;
    ucp_context_h created = nullptr;
    const ucs_status_t status = ucp_init(&parameters, config, &created);
    ucp_config_release(config);
    check("ucp_init", status);
    instance = created;
    owner = getpid();
    return instance;
}

sockaddr_in resolve(const std::string &host, const std::string &port) {
    addrinfo hints{}, *result = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    const int error = getaddrinfo(host.c_str(), port.c_str(), &hints, &result);
    if (error != 0) throw "UcxCommunicator: Can't resolve '" + host + "': " + gai_strerror(error) + ".";
    sockaddr_in address{};
    memcpy(&address, result->ai_addr, sizeof(address));
    freeaddrinfo(result);
    return address;
}

bool same_place(const sockaddr_storage &a, const sockaddr_storage &b) {
    if (a.ss_family != AF_INET || b.ss_family != AF_INET) return false;
    const auto &x = reinterpret_cast<const sockaddr_in &>(a), &y = reinterpret_cast<const sockaddr_in &>(b);
    return x.sin_port == y.sin_port && x.sin_addr.s_addr == y.sin_addr.s_addr;
}

/**
 * Over TCP, UCX does not always notice that the other machine, or the network, has disappeared: a connection that waits
 * for an answer may wait for ever, and one with data on their way a quarter of an hour. But it keeps the socket with
 * which the connection was opened, where nothing travels any more, and reports its end. So the kernel probes that one:
 * it answers also for a process that is busy. UCX_TCP_USER_TIMEOUT would end connections whose peer does not read.
 */
void probe_peer(ucp_ep_h endpoint) {
    ucp_ep_attr_t ends{};
    ends.field_mask = UCP_EP_ATTR_FIELD_LOCAL_SOCKADDR | UCP_EP_ATTR_FIELD_REMOTE_SOCKADDR;
    if (ucp_ep_query(endpoint, &ends) != UCS_OK) return;
    DIR *files = opendir("/proc/self/fd");
    if (files == nullptr) return;
    while (const dirent *file = readdir(files)) {
        const int fd = atoi(file->d_name);
        sockaddr_storage local{}, remote{};
        socklen_t local_size = sizeof(local), remote_size = sizeof(remote);
        if (getsockname(fd, reinterpret_cast<sockaddr *>(&local), &local_size) != 0 ||
            getpeername(fd, reinterpret_cast<sockaddr *>(&remote), &remote_size) != 0 ||
            !same_place(local, ends.local_sockaddr) || !same_place(remote, ends.remote_sockaddr))
            continue;  // none is found if the adapter opened the connection: then it also sees a lost peer
        const int enabled = 1, idle = 15, interval = 5, probes = 6;  // as in TcpCommunicator
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &interval, sizeof(interval));
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &probes, sizeof(probes));
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &enabled, sizeof(enabled));
        break;
    }
    closedir(files);
}

class UcxCommunicator : public Communicator {
 public:
    UcxCommunicator(std::string host, std::string port) : mHost(std::move(host)), mPort(std::move(port)) {}
    ~UcxCommunicator() override {
        Close();
        StopListening();
    }
    UcxCommunicator(const UcxCommunicator &) = delete;
    UcxCommunicator &operator=(const UcxCommunicator &) = delete;

    std::string to_string() override { return "ucxcommunicator"; }
    bool Inheritable() const override { return false; }
    void SetPatience(int seconds) override {
        mDeadline = seconds > 0 ? Clock::now() + std::chrono::seconds(seconds) : Clock::time_point::max();
    }

    void Serve() override {
        CreateWorker();
        const sockaddr_in address = resolve(mHost, mPort);
        ucp_listener_params_t parameters{};
        parameters.field_mask = UCP_LISTENER_PARAM_FIELD_SOCK_ADDR | UCP_LISTENER_PARAM_FIELD_CONN_HANDLER;
        parameters.sockaddr.addr = reinterpret_cast<const sockaddr *>(&address);
        parameters.sockaddr.addrlen = sizeof(address);
        parameters.conn_handler.cb = [](ucp_conn_request_h request, void *self) {
            static_cast<UcxCommunicator *>(self)->mRequests.push_back(request);
        };
        parameters.conn_handler.arg = this;
        check("listen on " + mHost + ":" + mPort, ucp_listener_create(mWorker, &parameters, &mListener));
    }

    const Communicator *Accept() const override {
        auto *self = const_cast<UcxCommunicator *>(this);
        for (;;) {
            self->WaitUntil([self] { return !self->mRequests.empty(); });
            ucp_conn_request_h request = self->mRequests.front();
            self->mRequests.pop_front();
            std::unique_ptr<UcxCommunicator> client(new UcxCommunicator(mHost, mPort));
            try {
                client->CreateWorker();
                ucp_ep_params_t parameters{};
                parameters.field_mask = UCP_EP_PARAM_FIELD_CONN_REQUEST;
                parameters.conn_request = request;
                client->CreateEndpoint(parameters);
                client->mStranger = true;  // greeted by whoever serves it: others must be able to connect meanwhile
                return client.release();
            } catch (const std::string &) {
                // That client gave up: wait for another.
            }
        }
    }

    void Connect() override {
        try {
            CreateWorker();
            const sockaddr_in address = resolve(mHost, mPort);
            ucp_ep_params_t parameters{};
            parameters.field_mask = UCP_EP_PARAM_FIELD_FLAGS | UCP_EP_PARAM_FIELD_SOCK_ADDR;
            parameters.flags = UCP_EP_PARAMS_FLAGS_CLIENT_SERVER;
            parameters.sockaddr.addr = reinterpret_cast<const sockaddr *>(&address);
            parameters.sockaddr.addrlen = sizeof(address);
            CreateEndpoint(parameters);
            Greet(true);
        } catch (...) {
            Destroy(true);  // leaves the object ready for another attempt
            throw;
        }
    }

    size_t Read(char *buffer, size_t size) override {
        if (mEndpoint == nullptr) return 0;
        if (mStranger) Greet(false);
        Sync();
        size_t done = 0;
        while (done < size) {
            if (mInboundHead == mInboundTail) {
                size_t length = 0;
                ucp_tag_message_h message = mEnd ? nullptr : Next(length);
                if (message == nullptr) break;
                if (length > kPiece) throw std::string("UcxCommunicator: unexpected message.");
                mInbound.resize(kPiece);
                Receive(mInbound.data(), length, message);
                mInboundHead = 0;
                mInboundTail = length;
                if (length == 0) mEnd = true;
                continue;
            }
            const size_t chunk = std::min(size - done, mInboundTail - mInboundHead);
            memcpy(buffer + done, mInbound.data() + mInboundHead, chunk);
            mInboundHead += chunk;
            done += chunk;
        }
        return done;
    }

    size_t Write(const char *buffer, size_t size) override {
        if (mEndpoint == nullptr) throw std::string("UcxCommunicator: Write on a closed connection.");
        if (mStranger) Greet(false);
        for (size_t done = 0; done < size;) {
            Slot &slot = mSlots[mSlot];
            if (slot.used == 0) {
                Complete(slot.request);  // the previous content, if still on its way
                slot.data.resize(kPiece);
            }
            const size_t chunk = std::min(size - done, kPiece - slot.used);
            memcpy(slot.data.data() + slot.used, buffer + done, chunk);
            slot.used += chunk;
            done += chunk;
            if (slot.used == kPiece) Flush();
        }
        return size;
    }

    /**
     * The sender of a large message must take part until it is delivered, and after this the thread may go back to the
     * program for long. A small one is complete as soon as it is sent.
     */
    void Sync() override {
        Flush();
        for (Slot &slot : mSlots) Complete(slot.request);
    }

    void Close() override {
        if (mEndpoint == nullptr) return;
        if (!mPeerClosed) {
            try {
                SetPatience(kFarewell);
                Sync();
                void *last = Send(nullptr, 0);
                Complete(last);
            } catch (const std::string &) {
                // The peer is gone; nothing left to deliver.
                mPeerClosed = true;
            }
        }
        Destroy(mPeerClosed);
    }

    void StopListening() override {
        if (mListener != nullptr) {
            for (ucp_conn_request_h request : mRequests) ucp_listener_reject(mListener, request);
            mRequests.clear();
            ucp_listener_destroy(mListener);
            mListener = nullptr;
            DestroyWorker();
        }
    }

    std::unique_ptr<Communicator> SessionListener(std::uint16_t &port) const override {
        std::unique_ptr<UcxCommunicator> listener(new UcxCommunicator(mHost, "0"));
        listener->Serve();
        ucp_listener_attr_t attributes{};
        attributes.field_mask = UCP_LISTENER_ATTR_FIELD_SOCKADDR;
        check("ucp_listener_query", ucp_listener_query(listener->mListener, &attributes));
        port = ntohs(reinterpret_cast<const sockaddr_in *>(&attributes.sockaddr)->sin_port);
        return listener;
    }

    /** Asked by another thread, while the owner may be busy with a request and not look. */
    bool PeerClosed() const override {
        if (mPeerClosed || mEnd) return true;
        std::unique_lock<std::mutex> lock(mMutex, std::try_to_lock);
        if (!lock.owns_lock() || mSleeping || mWorker == nullptr) return mPeerClosed;
        for (int i = 0; i < 64 && ucp_worker_progress(mWorker) != 0; i++) {
        }
        return mPeerClosed;
    }

 private:
    struct Slot {
        std::vector<char> data;
        size_t used = 0;
        void *request = nullptr;
    };

    void CreateWorker() {
        ucp_worker_params_t parameters{};
        parameters.field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE;
        parameters.thread_mode = UCS_THREAD_MODE_SERIALIZED;
        check("ucp_worker_create", ucp_worker_create(context(), &parameters, &mWorker));
        check("ucp_worker_get_efd", ucp_worker_get_efd(mWorker, &mEvents));
    }
    void CreateEndpoint(ucp_ep_params_t &parameters) {
        parameters.field_mask |= UCP_EP_PARAM_FIELD_ERR_HANDLER | UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE;
        parameters.err_mode = UCP_ERR_HANDLING_MODE_PEER;
        parameters.err_handler.cb = [](void *self, ucp_ep_h, ucs_status_t) {
            static_cast<UcxCommunicator *>(self)->mPeerClosed = true;
        };
        parameters.err_handler.arg = this;
        std::lock_guard<std::mutex> lock(mMutex);
        check("ucp_ep_create", ucp_ep_create(mWorker, &parameters, &mEndpoint));
    }
    /** A connection exists only when a message has crossed it in both directions. */
    void Greet(bool client) {
        mStranger = false;
        char byte = 1;
        if (client) {
            SetPatience(15);
            Write(&byte, 1);
            Sync();
        }
        if (Read(&byte, 1) != 1) throw std::string("UcxCommunicator: the connection was refused.");
        if (!client) {  // within the time that the session allows
            Write(&byte, 1);
            Sync();
        } else {
            SetPatience(0);
        }
        std::lock_guard<std::mutex> lock(mMutex);
        probe_peer(mEndpoint);
    }

    /**
     * Runs the worker until the condition holds: first without rest, then sleeping until something happens. If the
     * connection closes it returns anyway, after the given time: the caller must look at the condition again.
     */
    template <class Condition>
    void WaitUntil(Condition condition, std::chrono::seconds aftermath = std::chrono::seconds(0)) {
        const bool limited = mDeadline != Clock::time_point::max();
        auto moved = Clock::now(), surrender = Clock::time_point::max();
        std::unique_lock<std::mutex> lock(mMutex);
        for (;;) {
            bool active = false;
            while (ucp_worker_progress(mWorker) != 0) active = true;
            bool done = condition();
            if (done && !limited) return;
            const auto now = Clock::now();
            if (!done && mPeerClosed) {
                if (surrender == Clock::time_point::max()) surrender = now + aftermath;
                done = now >= surrender;
                if (done && !limited) return;
            }
            if (done && now < mDeadline) return;
            if (active) moved = now;
            if (now >= mDeadline)
                throw std::string("UcxCommunicator: the peer does not answer.");
            if (now - moved < std::chrono::microseconds(100)) continue;
            const ucs_status_t status = ucp_worker_arm(mWorker);
            if (status == UCS_ERR_BUSY) continue;
            check("ucp_worker_arm", status);
            mSleeping = true;  // whoever ran the worker now would take the event
            lock.unlock();
            pollfd state{mEvents, POLLIN, 0};
            const auto left =
                std::min<Clock::duration>(std::min(mDeadline, surrender) - now, std::chrono::seconds(kLook));
            const int ready = ::poll(&state, 1, static_cast<int>(left / std::chrono::milliseconds(1)) + 1);
            const int error = errno;
            lock.lock();
            mSleeping = false;
            if (ready < 0 && error != EINTR) throw "UcxCommunicator: poll: " + std::string(strerror(error)) + ".";
            moved = Clock::now();
        }
    }

    void *Send(const char *data, size_t size) {
        if (mPeerClosed) throw std::string("UcxCommunicator: Send failed: connection closed by peer.");
        ucp_request_param_t parameters{};
        std::lock_guard<std::mutex> lock(mMutex);
        void *request = ucp_tag_send_nbx(mEndpoint, data, size, kTag, &parameters);
        if (UCS_PTR_IS_ERR(request)) fail("Send failed", UCS_PTR_STATUS(request));
        return request;
    }

    /** Waits for a request and forgets it. */
    void Complete(void *&request) {
        if (request == nullptr) return;
        void *current = request;
        ucs_status_t status = UCS_INPROGRESS;
        // Requests of a broken connection usually end, with an error. Not that of a message of which only the first
        // fragments have arrived: UCX would keep it for ever.
        WaitUntil([&] { return (status = ucp_request_check_status(current)) != UCS_INPROGRESS; },
                  std::chrono::seconds(kAftermath));
        request = nullptr;
        {
            // If it has not ended, UCX still knows its buffer, which lives longer than the worker.
            std::lock_guard<std::mutex> lock(mMutex);
            ucp_request_free(current);
        }
        if (status == UCS_INPROGRESS) throw std::string("UcxCommunicator: Transfer failed: connection closed by peer.");
        if (status != UCS_OK) {
            mPeerClosed = true;
            fail("Transfer failed", status);
        }
    }

    void Flush() {
        Slot &slot = mSlots[mSlot];
        if (slot.used == 0) return;
        const size_t size = slot.used;
        slot.used = 0;
        slot.request = Send(slot.data.data(), size);
        mSlot = (mSlot + 1) % kInFlight;
    }

    /** The next message, or null if there will be none. */
    ucp_tag_message_h Next(size_t &length) {
        ucp_tag_recv_info_t info{};
        ucp_tag_message_h message = nullptr;
        auto look = [&] { return (message = ucp_tag_probe_nb(mWorker, kTag, kWholeTag, 1, &info)) != nullptr; };
        WaitUntil(look);
        if (message == nullptr) {  // closed: what had already arrived is still valid
            std::lock_guard<std::mutex> lock(mMutex);
            look();
        }
        length = info.length;
        return message;
    }

    void Receive(char *buffer, size_t size, ucp_tag_message_h message) {
        ucp_request_param_t parameters{};
        void *request;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            request = ucp_tag_msg_recv_nbx(mWorker, buffer, size, message, &parameters);
        }
        try {
            if (UCS_PTR_IS_ERR(request)) fail("Receive failed", UCS_PTR_STATUS(request));
            Complete(request);
        } catch (...) {
            mEnd = true;  // what follows a lost piece is not the stream
            throw;
        }
    }

    void Destroy(bool force) {
        if (mEndpoint != nullptr) {
            std::lock_guard<std::mutex> lock(mMutex);
            ucp_request_param_t parameters{};
            parameters.op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS;
            parameters.flags = force ? UCP_EP_CLOSE_FLAG_FORCE : 0;
            void *request = ucp_ep_close_nbx(mEndpoint, &parameters);
            const auto limit = Clock::now() + std::chrono::seconds(kFarewell);
            if (UCS_PTR_IS_PTR(request)) {
                while (ucp_request_check_status(request) == UCS_INPROGRESS && Clock::now() < limit)
                    if (ucp_worker_progress(mWorker) == 0) std::this_thread::yield();
                ucp_request_free(request);
            }
            for (Slot &slot : mSlots) {
                if (slot.request != nullptr) ucp_request_free(slot.request);
                slot.request = nullptr;
                slot.used = 0;
            }
            mEndpoint = nullptr;
        }
        DestroyWorker();
        mInboundHead = mInboundTail = 0;
        mSlot = 0;
        mEnd = mPeerClosed = mStranger = false;
        SetPatience(0);
    }
    void DestroyWorker() {
        std::lock_guard<std::mutex> lock(mMutex);
        if (mWorker != nullptr) ucp_worker_destroy(mWorker);
        mWorker = nullptr;
        mEvents = -1;
    }

    std::string mHost, mPort;
    mutable std::mutex mMutex;  // of the worker
    ucp_worker_h mWorker = nullptr;
    ucp_listener_h mListener = nullptr;
    ucp_ep_h mEndpoint = nullptr;
    int mEvents = -1;
    std::deque<ucp_conn_request_h> mRequests;
    std::atomic<bool> mPeerClosed{false}, mEnd{false};
    bool mSleeping = false;
    Clock::time_point mDeadline = Clock::time_point::max();
    bool mStranger = false;  // a client that has not been greeted yet
    Slot mSlots[kInFlight];
    size_t mSlot = 0;
    std::vector<char> mInbound;
    size_t mInboundHead = 0, mInboundTail = 0;
};
}  // namespace

extern "C" std::shared_ptr<Communicator> create_communicator(std::shared_ptr<gvirtus::communicators::Endpoint> end) {
    auto endpoint = std::dynamic_pointer_cast<gvirtus::communicators::Endpoint_Rdma>(end);
    if (endpoint == nullptr) throw std::string("UcxCommunicator: not an endpoint for UCX.");
    return std::make_shared<UcxCommunicator>(endpoint->address(), std::to_string(endpoint->port()));
}
