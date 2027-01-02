#include "Lanes.h"

#include <gvirtus/common/Session.h>
#include <gvirtus/common/Wire.h>
#include <gvirtus/communicators/Pack.h>
#include <gvirtus/frontend/AddressSpace.h>
#include <gvirtus/frontend/Frontend.h>
#include <gvirtus/frontend/Servers.h>
#include <gvirtus/frontend/Threads.h>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <system_error>
#include <vector>

using gvirtus::common::LaneHeader;
using gvirtus::communicators::Communicator;
using gvirtus::frontend::Frontend;
using gvirtus::frontend::ManagedMemory;
using gvirtus::frontend::lanes::Open;
using gvirtus::frontend::lanes::Turn;
namespace servers = gvirtus::frontend::servers;
namespace pack = gvirtus::communicators::pack;

namespace {
constexpr std::uint32_t kPart = 1u << 20;

Open &opener() {
    static auto *open = new Open();
    return *open;
}
struct Limits {
    std::atomic<unsigned> lanes{0}, best{0};
    std::atomic<size_t> least{0}, before{0};
    std::atomic<bool> slow{false};
} limits[servers::kLimit];

bool packing(int server) {
    static const int asked = [] {
        const char *value = getenv("GVIRTUS_PACK");
        return value != nullptr && *value != 0 ? (*value != '0') : -1;
    }();
    return asked >= 0 ? asked != 0 : limits[server].slow.load();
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
unsigned wanted(int server) {
    const int asked = asked_number();
    const unsigned number = asked >= 0 ? asked
                                       : std::min(limits[server].best.load(), gvirtus::frontend::Processors() / 2);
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
    explicit Pool(int server) : mServer(server) {}
    const pid_t owner = getpid();
    std::mutex turn;  // held during a copy
    std::uint64_t transfers = 0;

    /** False while the copies, this one included, are too few to repay the opening. Called with the turn. */
    bool Worth(size_t size) {
        if (!mConnections.empty() || asked_number() >= 0) return true;
        mSeen += size;
        return mSeen >= limits[mServer].before;
    }

    bool Start(unsigned lanes) {
        if (!mConnections.empty()) return !mBroken;
        if (mBroken) return false;
        try {
            mConnections = opener()(mServer, lanes);
        } catch (const std::string &e) {
            Frontend::Warn("large copies use one connection: " + e);
            mBroken = true;
            return false;
        }
        size_t started = 0;
        try {
            for (; started < mConnections.size(); started++)
                gvirtus::frontend::StartHelperThread([this, connection = mConnections[started]] { Work(*connection); });
        } catch (const std::system_error &) {  // no more threads: those that there are
            mConnections.resize(started);
        }
        return !(mBroken = mConnections.empty());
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
        std::vector<char> scratch(packing(mServer) ? pack::Room(kPart) : 0);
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
        const auto request = LaneHeader::Make(LaneHeader::Fetch, mJob.transfer, 0, 0, packing(mServer));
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

    const int mServer;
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

std::atomic<Pool *> pools[servers::kLimit];
/** The one of this process: a forked one has none of its threads. */
Pool *pool(int server) {
    std::atomic<Pool *> &current = pools[server];
    Pool *p = current.load();
    while (p == nullptr || p->owner != getpid()) {
        auto *fresh = new Pool(server);
        if (current.compare_exchange_strong(p, fresh)) return fresh;
        delete fresh;
    }
    return p;
}
}  // namespace

void gvirtus::frontend::lanes::Configure(Open open) { opener() = std::move(open); }
void gvirtus::frontend::lanes::SetLimit(int server, unsigned lanes, unsigned best, size_t least, bool pack,
                                         size_t before) {
    limits[server].slow = pack;
    limits[server].before = before;
    limits[server].best = best;
    limits[server].least = least;
    limits[server].lanes = lanes;
}

bool Turn::Take(Turn &turn, size_t size) {
    const int server = servers::Current();
    const unsigned lanes = std::min(wanted(server), limits[server].lanes.load());
    if (size < limits[server].least || lanes < 2) return false;
    Pool *p = pool(server);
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
