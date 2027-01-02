#include "Lanes.h"

#include <gvirtus/common/Session.h>
#include <gvirtus/common/Wire.h>
#include <gvirtus/communicators/Pack.h>
#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Frontend.h>

#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

using gvirtus::common::LaneHeader;
using gvirtus::communicators::Communicator;
using gvirtus::frontend::Frontend;
using gvirtus::frontend::ManagedMemory;
using gvirtus::frontend::lanes::Open;
using gvirtus::frontend::lanes::Turn;
namespace pack = gvirtus::communicators::pack;

namespace {
constexpr std::uint32_t kPart = 1u << 20;

Open &opener() {
    static auto *open = new Open();
    return *open;
}
std::atomic<unsigned> server_limit{0}, best_number{0};
std::atomic<size_t> least_size{0}, bytes_before{0};
std::atomic<bool> slow_network{false};

bool packing() {
    static const int asked = [] {
        const char *value = getenv("GVIRTUS_PACK");
        return value != nullptr && *value != 0 ? (*value != '0') : -1;
    }();
    return asked >= 0 ? asked != 0 : slow_network.load();
}

/** The number that the user wants, or -1. */
int asked_number() {
    static const int asked = [] {
        const char *value = getenv("GVIRTUS_LANES");
        return value != nullptr && *value != 0 ? std::max(0, atoi(value)) : -1;
    }();
    return asked;
}

/** Wanted by the user, or as many as help without taking the processors of the program. */
unsigned wanted() {
    const int asked = asked_number();
    const unsigned number = asked >= 0 ? asked : std::min(best_number.load(), std::thread::hardware_concurrency() / 2);
    return std::min(number, gvirtus::common::kLanesLimit);
}

struct Job {
    char *host = nullptr;
    size_t size = 0;
    bool to_device = false;
    std::uint64_t transfer = 0;
    std::atomic<size_t> next{0}, moved{0};
};

/** Never destroyed: its threads end with the process. */
class Pool {
 public:
    const pid_t owner = getpid();
    std::mutex turn;  // held during a copy
    std::uint64_t transfers = 0;

    /** False while the copies, this one included, are too few to repay the opening. Called with the turn. */
    bool Worth(size_t size) {
        if (!mConnections.empty() || asked_number() >= 0) return true;
        mSeen += size;
        return mSeen >= bytes_before;
    }

    bool Start(unsigned lanes) {
        if (!mConnections.empty()) return !mBroken;
        if (mBroken) return false;
        try {
            mConnections = opener()(lanes);
        } catch (const std::string &e) {
            Frontend::Warn("large copies use one connection: " + e);
            mBroken = true;
            return false;
        }
        sigset_t all, previous;  // the signals of the program are for its threads
        sigfillset(&all);
        for (int fault : {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT}) sigdelset(&all, fault);
        pthread_sigmask(SIG_SETMASK, &all, &previous);
        for (const auto &connection : mConnections) std::thread([this, connection] { Work(*connection); }).detach();
        pthread_sigmask(SIG_SETMASK, &previous, nullptr);
        return true;
    }

    size_t Run(char *host, size_t size, bool to_device, std::uint64_t transfer) {
        std::unique_lock<std::mutex> lock(mMutex);
        mJob.host = host, mJob.size = size, mJob.to_device = to_device, mJob.transfer = transfer;
        mJob.next = mJob.moved = 0;
        mWorking = mConnections.size();
        mRound++;
        mChanged.notify_all();
        mChanged.wait(lock, [this] { return mWorking == 0; });
        if (mBroken) throw mError;
        return mJob.moved;
    }

 private:
    void Work(Communicator &lane) {
        ManagedMemory::DeclareHelperThread();
        const ManagedMemory::Transport transport;
        for (std::uint64_t round = 0;;) {
            {
                std::unique_lock<std::mutex> lock(mMutex);
                mChanged.wait(lock, [&] { return mRound != round; });
                round = mRound;
            }
            std::string error;
            if (!mBroken) try {
                    mJob.to_device ? Send(lane) : Receive(lane);
                } catch (const std::string &e) {
                    error = e;
                }
            if (!error.empty()) {
                // The server notices by the connections, and ends the copy; then so do the other lanes.
                std::lock_guard<std::mutex> lock(mMutex);
                if (mError.empty()) mError = error;
                mBroken = true;
            }
            if (mBroken) lane.Close();
            std::lock_guard<std::mutex> lock(mMutex);
            if (--mWorking == 0) mChanged.notify_all();
        }
    }

    void Send(Communicator &lane) {
        std::vector<char> scratch(packing() ? pack::Room(kPart) : 0);
        while (!mBroken) {
            const size_t offset = mJob.next.fetch_add(kPart);
            if (offset >= mJob.size) return;
            const size_t size = std::min<size_t>(kPart, mJob.size - offset);
            const size_t packed = scratch.empty() ? 0 : pack::Pack(mJob.host + offset, size, scratch.data());
            const auto header = LaneHeader::Make(LaneHeader::Part, mJob.transfer, offset, size,
                                                 static_cast<std::uint32_t>(packed));
            lane.Write(reinterpret_cast<const char *>(&header), sizeof(header));
            packed > 0 ? lane.Write(scratch.data(), packed) : lane.Write(mJob.host + offset, size);
            lane.Sync();
            mJob.moved += size;
        }
    }

    void Receive(Communicator &lane) {
        const auto request = LaneHeader::Make(LaneHeader::Fetch, mJob.transfer, 0, 0, packing());
        std::vector<char> scratch;
        lane.Write(reinterpret_cast<const char *>(&request), sizeof(request));
        lane.Sync();
        for (;;) {
            LaneHeader header;
            lane.ReadExact(reinterpret_cast<char *>(&header), sizeof(header));
            if (!header.Valid() || header.transfer != mJob.transfer) throw std::string("unexpected message on a lane");
            if (header.kind == LaneHeader::End) return;
            if (header.kind != LaneHeader::Part || header.offset > mJob.size || header.size > mJob.size - header.offset)
                throw std::string("unexpected part on a lane");
            if (header.packed > 0) {
                if (header.packed > pack::Room(header.size)) throw std::string("unexpected part on a lane");
                if (scratch.size() < header.packed) scratch.resize(header.packed);
                lane.ReadExact(scratch.data(), header.packed);
                if (!pack::Unpack(scratch.data(), header.packed, mJob.host + header.offset, header.size))
                    throw std::string("malformed content on a lane");
            } else {
                lane.ReadExact(mJob.host + header.offset, header.size);
            }
            mJob.moved += header.size;
        }
    }

    std::vector<std::shared_ptr<Communicator>> mConnections;
    std::uint64_t mSeen = 0;  // bytes of the copies before the lanes
    std::mutex mMutex;
    std::condition_variable mChanged;
    std::uint64_t mRound = 0;
    size_t mWorking = 0;
    std::atomic<bool> mBroken{false};
    std::string mError;
    Job mJob;
};

std::atomic<Pool *> current{nullptr};
/** The one of this process: a forked one has none of its threads. */
Pool *pool() {
    Pool *p = current.load();
    while (p == nullptr || p->owner != getpid()) {
        auto *fresh = new Pool();
        if (current.compare_exchange_strong(p, fresh)) return fresh;
        delete fresh;
    }
    return p;
}
}  // namespace

void gvirtus::frontend::lanes::Configure(Open open) { opener() = std::move(open); }
void gvirtus::frontend::lanes::SetLimit(unsigned lanes, unsigned best, size_t least, bool pack, size_t before) {
    slow_network = pack;
    bytes_before = before;
    best_number = best;
    least_size = least;
    server_limit = lanes;
}

bool Turn::Take(Turn &turn, size_t size) {
    const unsigned lanes = std::min(wanted(), server_limit.load());
    if (size < least_size || lanes < 2) return false;
    Pool *p = pool();
    if (!p->turn.try_lock()) return false;  // the other copy has the processors and the network already
    if (!p->Worth(size) || !p->Start(lanes)) {
        p->turn.unlock();
        return false;
    }
    turn.mPool = p;
    turn.mTransfer = ++p->transfers;
    turn.mPart = kPart;
    return true;
}

Turn::~Turn() {
    if (mPool != nullptr) static_cast<Pool *>(mPool)->turn.unlock();
}

size_t Turn::Move(char *host, size_t size, bool to_device) {
    return static_cast<Pool *>(mPool)->Run(host, size, to_device, mTransfer);
}
