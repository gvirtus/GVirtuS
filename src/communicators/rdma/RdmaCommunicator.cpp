//
// Created by Mariano Aponte on 07/12/23.
//

#include "RdmaCommunicator.h"

#include <gvirtus/communicators/Endpoint.h>
#include <gvirtus/communicators/Endpoint_Rdma.h>

#include <arpa/inet.h>
#include <netdb.h>
#include <poll.h>
#include <sched.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>

using gvirtus::communicators::RdmaCommunicator;

namespace {
constexpr int kResolveTimeoutMs = 5000;
constexpr int kAcceptTimeoutMs = 5000;  // for the last message of a client that connects: nobody else can meanwhile
// Receive slots for credit-only messages, which are not covered by data credits.
// Credits are returned in batches of half a ring, so at most two such messages
// can be outstanding.
constexpr int kControlSlots = 4;
// Distinguishes receive from send work requests in a completion.
constexpr std::uint64_t kReceiveFlag = 1ull << 32;
constexpr std::uint64_t kCredits = kReceiveFlag - 1, kProbe = kReceiveFlag - 2;  // sends without a slot
constexpr int kLook = 10;  // seconds without news after which the peer is probed

[[noreturn]] void fail(const std::string &what) {
    throw "RdmaCommunicator: " + what + ": " + std::string(strerror(errno)) + ".";
}

/** Waits for the next connection-manager event and checks that it is expected. */
rdma_cm_id *expect_event(rdma_event_channel *channel, rdma_cm_event_type expected, int timeout = -1) {
    rdma_cm_event *event = nullptr;
    pollfd state{channel->fd, POLLIN, 0};
    int ready;
    while ((ready = ::poll(&state, 1, timeout)) < 0 && errno == EINTR) {
    }
    if (ready == 0) throw std::string("RdmaCommunicator: the peer does not complete the connection.");
    while (rdma_get_cm_event(channel, &event) != 0)
        if (errno != EINTR) fail("rdma_get_cm_event");
    const auto type = event->event;
    const int status = event->status;
    rdma_cm_id *id = event->id;
    rdma_ack_cm_event(event);
    if (type != expected)
        throw "RdmaCommunicator: expected " + std::string(rdma_event_str(expected)) + ", got " +
              rdma_event_str(type) + " (status " + std::to_string(status) + ").";
    return id;
}

sockaddr_in resolve(const std::string &hostname, const std::string &port) {
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo *result = nullptr;
    const int rc = getaddrinfo(hostname.c_str(), port.c_str(), &hints, &result);
    if (rc != 0)
        throw "RdmaCommunicator: Can't resolve '" + hostname + "': " + gai_strerror(rc) + ".";
    sockaddr_in address{};
    memcpy(&address, result->ai_addr, sizeof(address));
    freeaddrinfo(result);
    return address;
}

rdma_conn_param connection_parameters() {
    rdma_conn_param param{};
    param.retry_count = 7;
    param.rnr_retry_count = 7;  // 7 = retry forever while the receiver is busy
    return param;
}
}  // namespace

RdmaCommunicator::RdmaCommunicator(const std::string &hostname, const std::string &port)
    : mHostname(hostname), mPort(port) {
    if (port.empty()) throw std::string("RdmaCommunicator: Port not specified.");
}

RdmaCommunicator::RdmaCommunicator(rdma_cm_id *id) : mId(id) {}

RdmaCommunicator::~RdmaCommunicator() { Close(); }

void RdmaCommunicator::SetupQueuePair() {
    // Without it, after a fork() of the program the adapter could go on using pages that only the child still has.
    static const int fork_safe = ibv_fork_init();
    (void)fork_safe;
    constexpr int kReceiveSlots = kRingDepth + kControlSlots;
    constexpr int kSendSlots = kRingDepth;

    if ((mPd = ibv_alloc_pd(mId->verbs)) == nullptr) fail("ibv_alloc_pd");
    if ((mCompletionChannel = ibv_create_comp_channel(mId->verbs)) == nullptr)
        fail("ibv_create_comp_channel");
    const int depth = kReceiveSlots + kSendSlots + kControlSlots + 1;
    if ((mCq = ibv_create_cq(mId->verbs, depth, nullptr, mCompletionChannel, 0)) == nullptr)
        fail("ibv_create_cq");

    ibv_qp_init_attr attributes{};
    attributes.send_cq = mCq;
    attributes.recv_cq = mCq;
    attributes.qp_type = IBV_QPT_RC;
    attributes.sq_sig_all = 1;
    attributes.cap.max_send_wr = kSendSlots + kControlSlots + 1;  // and a probe
    attributes.cap.max_recv_wr = kReceiveSlots;
    attributes.cap.max_send_sge = 1;
    attributes.cap.max_recv_sge = 1;
    if (rdma_create_qp(mId, mPd, &attributes) != 0) fail("rdma_create_qp");

    const size_t receiveBytes = kReceiveSlots * kChunkSize;
    const size_t sendBytes = kSendSlots * kChunkSize;
    if (posix_memalign(reinterpret_cast<void **>(&mRecvRing), 4096, receiveBytes) != 0 ||
        posix_memalign(reinterpret_cast<void **>(&mSendRing), 4096, sendBytes) != 0)
        throw std::string("RdmaCommunicator: Can't allocate the transfer rings.");
    if ((mRecvMr = ibv_reg_mr(mPd, mRecvRing, receiveBytes, IBV_ACCESS_LOCAL_WRITE)) == nullptr ||
        (mSendMr = ibv_reg_mr(mPd, mSendRing, sendBytes, IBV_ACCESS_LOCAL_WRITE)) == nullptr)
        fail("ibv_reg_mr (check the locked-memory limit, ulimit -l)");

    for (int slot = 0; slot < kReceiveSlots; slot++) PostReceive(slot);
    for (int slot = 0; slot < kSendSlots; slot++) mFreeSend.push_back(slot);
    mSendCredits = kRingDepth;
}

void RdmaCommunicator::PostReceive(int slot) {
    ibv_sge sge{};
    sge.addr = reinterpret_cast<std::uintptr_t>(mRecvRing + slot * kChunkSize);
    sge.length = kChunkSize;
    sge.lkey = mRecvMr->lkey;
    ibv_recv_wr request{}, *bad = nullptr;
    request.wr_id = kReceiveFlag | static_cast<std::uint64_t>(slot);
    request.sg_list = &sge;
    request.num_sge = 1;
    if ((errno = ibv_post_recv(mId->qp, &request, &bad)) != 0) fail("ibv_post_recv");
}

/** slot < 0 sends a message without payload that only returns credits. */
void RdmaCommunicator::PostSend(size_t length, std::uint32_t credits, int slot) {
    ibv_sge sge{};
    ibv_send_wr request{}, *bad = nullptr;
    request.wr_id = slot < 0 ? kCredits : static_cast<std::uint64_t>(slot);
    request.opcode = IBV_WR_SEND_WITH_IMM;
    request.imm_data = htonl(credits);
    if (slot >= 0) {
        sge.addr = reinterpret_cast<std::uintptr_t>(mSendRing + slot * kChunkSize);
        sge.length = static_cast<std::uint32_t>(length);
        sge.lkey = mSendMr->lkey;
        request.sg_list = &sge;
        request.num_sge = 1;
    }
    if ((errno = ibv_post_send(mId->qp, &request, &bad)) != 0) fail("ibv_post_send");
}

/**
 * A queue pair that only receives never learns that the other machine is dead. An empty write touches no memory there,
 * and its adapter answers without the processor: if it does not, the request fails.
 */
void RdmaCommunicator::Probe() {
    if (mProbing) return;
    ibv_send_wr request{}, *bad = nullptr;
    request.wr_id = kProbe;
    request.opcode = IBV_WR_RDMA_WRITE;
    if ((errno = ibv_post_send(mId->qp, &request, &bad)) != 0) fail("ibv_post_send");
    mProbing = true;
}

void RdmaCommunicator::ReturnCredits() {
    if (mPeerClosed || mCreditsToReturn < static_cast<std::uint32_t>(kRingDepth / 2)) return;
    PostSend(0, mCreditsToReturn, -1);
    mCreditsToReturn = 0;
}

bool RdmaCommunicator::PeerClosed() const {
    // After the connection is established, the only events are about its end.
    pollfd state{mChannel == nullptr ? -1 : mChannel->fd, POLLIN, 0};
    return mPeerClosed || (state.fd >= 0 && ::poll(&state, 1, 0) > 0);
}

bool RdmaCommunicator::Progress(bool wait) {
    const bool limited = mDeadline != std::chrono::steady_clock::time_point::max();
    // Looked at each time: a peer that sends one byte now and then is no better than a silent one.
    const auto late = [&] { return limited && std::chrono::steady_clock::now() >= mDeadline; };
    if (wait && late()) throw std::string("RdmaCommunicator: the peer does not answer.");
    ibv_wc completion{};
    int count = ibv_poll_cq(mCq, 1, &completion);
    if (count == 0 && wait) {
        // Spin briefly: a round trip takes a few microseconds and sleeping would
        // dominate it. Then block, so an idle connection costs no CPU.
        const auto start = std::chrono::steady_clock::now();
        for (auto now = start; count == 0 && now < start + mSpin; now = std::chrono::steady_clock::now()) {
            if (now > start + kLeastSpin) sched_yield();  // for long only if nobody else wants the processor
            count = ibv_poll_cq(mCq, 1, &completion);
        }

        while (count == 0) {
            if ((errno = ibv_req_notify_cq(mCq, 0)) != 0) fail("ibv_req_notify_cq");
            // A completion may have arrived before the notification was armed.
            if ((count = ibv_poll_cq(mCq, 1, &completion)) != 0) break;
            // Also watch the connection manager: a peer that dies while no
            // send is outstanding generates only a disconnect event there.
            pollfd fds[2] = {{mCompletionChannel->fd, POLLIN, 0}, {mChannel->fd, POLLIN, 0}};
            int limit = kLook * 1000;
            if (limited) {
                const auto left = mDeadline - std::chrono::steady_clock::now();
                limit = std::max(0, static_cast<int>(left / std::chrono::milliseconds(1))) + 1;
            }
            const int ready = ::poll(fds, 2, limit);
            if (ready < 0) {
                if (errno == EINTR) continue;
                fail("poll");
            }
            if (ready == 0) {
                if (late()) throw std::string("RdmaCommunicator: the peer does not answer.");
                Probe();
                continue;
            }
            if (fds[0].revents & POLLIN) {
                ibv_cq *cq = nullptr;
                void *context = nullptr;
                if (ibv_get_cq_event(mCompletionChannel, &cq, &context) != 0) fail("ibv_get_cq_event");
                ibv_ack_cq_events(cq, 1);
            } else if (fds[1].revents & POLLIN) {
                rdma_cm_event *event = nullptr;
                if (rdma_get_cm_event(mChannel, &event) != 0) fail("rdma_get_cm_event");
                const auto type = event->event;
                rdma_ack_cm_event(event);
                if (type == RDMA_CM_EVENT_DISCONNECTED || type == RDMA_CM_EVENT_DEVICE_REMOVAL) {
                    // Data that was already delivered still has to be consumed.
                    if ((count = ibv_poll_cq(mCq, 1, &completion)) != 0) break;
                    mPeerClosed = true;
                    return false;
                }
            }
            count = ibv_poll_cq(mCq, 1, &completion);
        }
    }
    if (count < 0) throw std::string("RdmaCommunicator: ibv_poll_cq failed.");
    if (count == 0) return false;

    if (completion.status != IBV_WC_SUCCESS) {
        // Flushed requests are how a queue pair reports an orderly disconnect.
        if (completion.status == IBV_WC_WR_FLUSH_ERR) {
            mPeerClosed = true;
            return false;
        }
        mPeerClosed = true;
        throw "RdmaCommunicator: work completion failed: " +
              std::string(ibv_wc_status_str(completion.status)) + ".";
    }

    if (completion.wr_id & kReceiveFlag) {
        const int slot = static_cast<int>(completion.wr_id & 0xffffffffu);
        mSendCredits += static_cast<int>(ntohl(completion.imm_data));
        if (completion.byte_len == 0)
            PostReceive(slot);
        else
            mReceived.push_back({slot, completion.byte_len, 0});
    } else if (completion.wr_id == kProbe) {
        mProbing = false;
    } else if (completion.wr_id != kCredits) {
        mFreeSend.push_back(static_cast<int>(completion.wr_id));
    }
    return true;
}

int RdmaCommunicator::AcquireSendSlot() {
    while (mFreeSend.empty() || mSendCredits == 0) {
        if (!Progress(true) && mPeerClosed)
            throw std::string("RdmaCommunicator: Send failed: connection closed by peer.");
    }
    const int slot = mFreeSend.back();
    mFreeSend.pop_back();
    return slot;
}

void RdmaCommunicator::FlushChunk() {
    if (mCurrentSend < 0) return;
    const int slot = mCurrentSend;
    const size_t length = mCurrentFill;
    mCurrentSend = -1;
    mCurrentFill = 0;
    mSendCredits--;
    PostSend(length, mCreditsToReturn, slot);
    mCreditsToReturn = 0;
}

size_t RdmaCommunicator::Write(const char *buffer, size_t size) {
    if (!mConnected) throw std::string("RdmaCommunicator: Write on a closed connection.");
    size_t done = 0;
    while (done < size) {
        if (mCurrentSend < 0) mCurrentSend = AcquireSendSlot();
        const size_t chunk = std::min(size - done, kChunkSize - mCurrentFill);
        memcpy(mSendRing + mCurrentSend * kChunkSize + mCurrentFill, buffer + done, chunk);
        mCurrentFill += chunk;
        done += chunk;
        if (mCurrentFill == kChunkSize) FlushChunk();
    }
    return size;
}

void RdmaCommunicator::Sync() { FlushChunk(); }

size_t RdmaCommunicator::Read(char *buffer, size_t size) {
    if (size == 0) return 0;
    if (!mConnected) return 0;
    FlushChunk();
    size_t done = 0;
    while (done < size) {
        if (mReceivedHead == mReceived.size()) {
            mReceived.clear();
            mReceivedHead = 0;
            if (!Progress(true) && mPeerClosed && mReceived.empty()) return done;
            continue;
        }
        Received &message = mReceived[mReceivedHead];
        const size_t chunk = std::min(size - done, message.length - message.offset);
        memcpy(buffer + done, mRecvRing + message.slot * kChunkSize + message.offset, chunk);
        message.offset += chunk;
        done += chunk;
        if (message.offset == message.length) {
            const int slot = message.slot;
            mReceivedHead++;
            if (!mPeerClosed) {
                PostReceive(slot);
                mCreditsToReturn++;
                ReturnCredits();
            }
        }
    }
    return done;
}

void RdmaCommunicator::Serve() {
    if ((mChannel = rdma_create_event_channel()) == nullptr) fail("rdma_create_event_channel");
    if (rdma_create_id(mChannel, &mListenId, nullptr, RDMA_PS_TCP) != 0) fail("rdma_create_id");
    int reuse = 1;
    rdma_set_option(mListenId, RDMA_OPTION_ID, RDMA_OPTION_ID_REUSEADDR, &reuse, sizeof(reuse));
    sockaddr_in address = resolve(mHostname, mPort);
    if (rdma_bind_addr(mListenId, reinterpret_cast<sockaddr *>(&address)) != 0)
        fail("rdma_bind_addr " + mHostname + ":" + mPort);
    if (rdma_listen(mListenId, 128) != 0) fail("rdma_listen");
}

std::uint16_t RdmaCommunicator::ListeningPort() const {
    return mListenId == nullptr ? 0 : ntohs(rdma_get_src_port(mListenId));
}

void RdmaCommunicator::StopListening() {
    if (mListenId != nullptr) rdma_destroy_id(mListenId);
    mListenId = nullptr;
    if (mChannel != nullptr) rdma_destroy_event_channel(mChannel);
    mChannel = nullptr;
}

std::unique_ptr<gvirtus::communicators::Communicator> RdmaCommunicator::SessionListener(
        std::uint16_t &port) const {
    std::unique_ptr<RdmaCommunicator> listener(new RdmaCommunicator(mHostname, "0"));
    listener->Serve();
    port = listener->ListeningPort();
    return listener;
}

const gvirtus::communicators::Communicator *RdmaCommunicator::Accept() const {
    rdma_cm_id *id = nullptr;
    for (;;) {
        rdma_cm_event *event = nullptr;
        if (rdma_get_cm_event(mChannel, &event) != 0) {
            if (errno == EINTR) continue;
            fail("rdma_get_cm_event");
        }
        const auto type = event->event;
        id = event->id;
        rdma_ack_cm_event(event);
        if (type == RDMA_CM_EVENT_CONNECT_REQUEST) break;
    }

    std::unique_ptr<RdmaCommunicator> client(new RdmaCommunicator(id));
    // Its own channel: connection events must not be consumed by the listener.
    if ((client->mChannel = rdma_create_event_channel()) == nullptr) fail("rdma_create_event_channel");
    if (rdma_migrate_id(id, client->mChannel) != 0) fail("rdma_migrate_id");
    client->SetupQueuePair();
    rdma_conn_param param = connection_parameters();
    if (rdma_accept(id, &param) != 0) fail("rdma_accept");
    expect_event(client->mChannel, RDMA_CM_EVENT_ESTABLISHED, kAcceptTimeoutMs);
    client->mConnected = true;
    return client.release();
}

void RdmaCommunicator::Connect() {
    try {
        if ((mChannel = rdma_create_event_channel()) == nullptr) fail("rdma_create_event_channel");
        if (rdma_create_id(mChannel, &mId, nullptr, RDMA_PS_TCP) != 0) fail("rdma_create_id");
        sockaddr_in address = resolve(mHostname, mPort);
        if (rdma_resolve_addr(mId, nullptr, reinterpret_cast<sockaddr *>(&address), kResolveTimeoutMs) != 0)
            fail("rdma_resolve_addr");
        expect_event(mChannel, RDMA_CM_EVENT_ADDR_RESOLVED);
        if (rdma_resolve_route(mId, kResolveTimeoutMs) != 0) fail("rdma_resolve_route");
        expect_event(mChannel, RDMA_CM_EVENT_ROUTE_RESOLVED);
        SetupQueuePair();
        rdma_conn_param param = connection_parameters();
        if (rdma_connect(mId, &param) != 0) fail("rdma_connect");
        expect_event(mChannel, RDMA_CM_EVENT_ESTABLISHED);
        mConnected = true;
    } catch (...) {
        Destroy();  // leaves the object ready for another attempt
        throw;
    }
}

void RdmaCommunicator::Close() {
    if (mConnected && !mPeerClosed) {
        try {
            FlushChunk();
            // Disconnecting discards unsent work, so let it drain first.
            while (static_cast<int>(mFreeSend.size()) < kRingDepth && !mPeerClosed) Progress(true);
        } catch (const std::string &) {
        }
    }
    if (mConnected) rdma_disconnect(mId);
    mConnected = false;
    Destroy();
}

void RdmaCommunicator::Destroy() {
    if (mId != nullptr && mId->qp != nullptr) rdma_destroy_qp(mId);
    if (mRecvMr != nullptr) ibv_dereg_mr(mRecvMr);
    if (mSendMr != nullptr) ibv_dereg_mr(mSendMr);
    if (mCq != nullptr) ibv_destroy_cq(mCq);
    if (mCompletionChannel != nullptr) ibv_destroy_comp_channel(mCompletionChannel);
    if (mPd != nullptr) ibv_dealloc_pd(mPd);
    if (mId != nullptr) rdma_destroy_id(mId);
    free(mRecvRing);
    free(mSendRing);
    mRecvMr = mSendMr = nullptr;
    mCq = nullptr;
    mCompletionChannel = nullptr;
    mPd = nullptr;
    mId = nullptr;
    mRecvRing = mSendRing = nullptr;
    mFreeSend.clear();
    mReceived.clear();
    mReceivedHead = 0;
    mCurrentSend = -1;
    mCurrentFill = 0;
    mCreditsToReturn = 0;
    mPeerClosed = false;
    mProbing = false;
    StopListening();
}

extern "C" std::shared_ptr<RdmaCommunicator> create_communicator(
        std::shared_ptr<gvirtus::communicators::Endpoint> end) {
    auto endpoint = std::dynamic_pointer_cast<gvirtus::communicators::Endpoint_Rdma>(end);
    if (endpoint == nullptr) throw std::string("RdmaCommunicator: not an RDMA endpoint.");
    return std::make_shared<RdmaCommunicator>(endpoint->address(), std::to_string(endpoint->port()));
}
