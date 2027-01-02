#include <gvirtus/backend/Transfer.h>
#include <gvirtus/common/Wire.h>
#include <gvirtus/communicators/Pack.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <string>

using gvirtus::backend::Transfer;
using gvirtus::common::LaneHeader;
using gvirtus::communicators::Communicator;

namespace pack = gvirtus::communicators::pack;

namespace {
struct Registry {
    std::mutex mutex;
    std::condition_variable changed;
    std::map<std::uint64_t, std::shared_ptr<Transfer>> running;
    std::uint64_t finished = 0;  // the numbers only grow
    int waiting = 0;             // lanes in Find()
};
Registry &registry() {
    static auto *instance = new Registry();
    return *instance;
}
constexpr auto kLook = std::chrono::milliseconds(500);

void send(Communicator &lane, LaneHeader::Kind kind, std::uint64_t transfer, std::uint64_t offset, std::uint64_t size,
          std::uint32_t packed = 0) {
    const auto header = LaneHeader::Make(kind, transfer, offset, size, packed);
    lane.Write(reinterpret_cast<const char *>(&header), sizeof(header));
}
}  // namespace

template <class Condition>
void Transfer::Wait(std::unique_lock<std::mutex> &lock, const Alive &alive, Condition condition) {
    while (!mChanged.wait_for(lock, kLook, condition)) {
        lock.unlock();
        const bool good = alive();
        lock.lock();
        if (good || condition()) continue;
        mFailed = mBroken = true;
        mChanged.notify_all();
        throw std::string("the client has gone during a copy");
    }
}

std::shared_ptr<Transfer> Transfer::Begin(std::uint64_t number, std::uint64_t total, bool to_device,
                                          std::vector<char *> ring, const std::vector<int> &free, size_t block,
                                          Alive alive) {
    std::shared_ptr<Transfer> transfer(new Transfer());
    transfer->mNumber = number;
    transfer->mTotal = total;
    transfer->mToDevice = to_device;
    transfer->mRing = std::move(ring);
    transfer->mBlock = block;
    transfer->mAlive = std::move(alive);
    transfer->mFree.assign(free.begin(), free.end());
    Registry &r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (number <= r.finished || !r.running.emplace(number, transfer).second)
        throw std::string("malformed copy: number");
    r.changed.notify_all();
    return transfer;
}

/** The lanes may be faster than the request. */
std::shared_ptr<Transfer> Transfer::Find(std::uint64_t number, Communicator &lane) {
    Registry &r = registry();
    std::unique_lock<std::mutex> lock(r.mutex);
    struct Count {  // destroyed before the lock
        int &value;
        explicit Count(int &v) : value(v) { value++; }
        ~Count() { value--; }
    } count(r.waiting);
    for (;;) {
        const auto it = r.running.find(number);
        if (it != r.running.end()) return it->second;
        if (number <= r.finished) return nullptr;
        if (r.changed.wait_for(lock, kLook) == std::cv_status::timeout && lane.PeerClosed())
            throw std::string("the client has gone before a copy");
    }
}

int Transfer::Waiting() {
    Registry &r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    return r.waiting;
}

bool Transfer::Arrived(Block &block) {
    std::unique_lock<std::mutex> lock(mMutex);
    if (mTaken == mTotal) return false;
    Wait(lock, mAlive, [&] { return mBroken || !mFull.empty(); });
    if (mBroken) throw std::string("a lane failed during a copy");
    block = mFull.front();
    mFull.pop_front();
    mTaken += block.size;
    return true;
}

void Transfer::Ready(const Block &block) {
    std::lock_guard<std::mutex> lock(mMutex);
    mFull.push_back(block);
    mChanged.notify_all();
}

int Transfer::Free(bool wait) {
    std::unique_lock<std::mutex> lock(mMutex);
    if (wait) Wait(lock, mAlive, [&] { return mFailed || !mFree.empty(); });
    if (mFailed || mFree.empty()) return -1;
    const int index = mFree.front();
    mFree.pop_front();
    return index;
}

bool Transfer::HasFree() {
    std::lock_guard<std::mutex> lock(mMutex);
    return !mFree.empty();
}
bool Transfer::HasArrived() {
    std::lock_guard<std::mutex> lock(mMutex);
    return !mFull.empty();
}

void Transfer::Release(int index) {
    if (index < 0) return;
    std::lock_guard<std::mutex> lock(mMutex);
    mFree.push_front(index);  // its content may still be in the cache: the next to be used
    mChanged.notify_all();
}

void Transfer::Fail() {
    std::lock_guard<std::mutex> lock(mMutex);
    mFailed = true;
    mChanged.notify_all();
}

void Transfer::Finish() {
    {
        // A lane that holds a block is reading or writing: this ends, if only because its connection does.
        std::unique_lock<std::mutex> lock(mMutex);
        mChanged.wait(lock, [&] { return mUsers == 0 && (mFailed || mToDevice || mMoved == mTotal); });
    }
    Registry &r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    r.running.erase(mNumber);
    r.finished = std::max(r.finished, mNumber);
    r.changed.notify_all();
}

void Transfer::Receive(Communicator &lane, std::uint64_t offset, std::uint64_t size, std::uint32_t packed) {
    int index = -1;
    {
        std::unique_lock<std::mutex> lock(mMutex);
        if (!mToDevice || size == 0 || size > mBlock || offset > mTotal || size > mTotal - offset ||
            size > mTotal - mMoved || packed > pack::Room(size)) {
            mFailed = mBroken = true;
            mChanged.notify_all();
            throw std::string("malformed copy: part");
        }
        mMoved += size;
        Wait(lock, [&lane] { return !lane.PeerClosed(); }, [&] { return mFailed || !mFree.empty(); });
        if (!mFailed) {
            index = mFree.front();
            mFree.pop_front();
            mUsers++;
        }
    }
    static thread_local std::vector<char> scratch;  // for what is packed, or thrown away
    if (index < 0 || packed > 0) scratch.resize(pack::Room(mBlock));
    try {
        lane.ReadExact(index < 0 || packed > 0 ? scratch.data() : mRing[index], packed > 0 ? packed : size);
        if (index >= 0 && packed > 0 && !pack::Unpack(scratch.data(), packed, mRing[index], size))
            throw std::string("malformed copy: packed content");
    } catch (...) {
        std::lock_guard<std::mutex> lock(mMutex);
        mFailed = mBroken = true;
        if (index >= 0) mUsers--;
        mChanged.notify_all();
        throw;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    if (index >= 0) mUsers--;
    mFull.push_back({index, offset, size});
    mChanged.notify_all();
}

void Transfer::Send(Communicator &lane, bool wanted) {
    static thread_local std::vector<char> scratch;
    if (wanted) scratch.resize(pack::Room(mBlock));
    for (;;) {
        Block block;
        {
            std::unique_lock<std::mutex> lock(mMutex);
            Wait(lock, [&lane] { return !lane.PeerClosed(); },
                 [&] { return mFailed || mMoved == mTotal || !mFull.empty(); });
            if (mFailed || mFull.empty()) return;
            block = mFull.front();
            mFull.pop_front();
            mMoved += block.size;
            mUsers++;
        }
        bool good = true;
        std::string error;
        try {
            const char *const content = mRing[block.index];
            const size_t packed = wanted ? pack::Pack(content, block.size, scratch.data()) : 0;
            send(lane, LaneHeader::Part, mNumber, block.offset, block.size, static_cast<std::uint32_t>(packed));
            packed > 0 ? lane.Write(scratch.data(), packed) : lane.Write(content, block.size);
            lane.Sync();
        } catch (const std::string &e) {
            good = false;
            error = e;
        }
        std::lock_guard<std::mutex> lock(mMutex);
        mUsers--;
        mFree.push_front(block.index);
        if (!good) mFailed = mBroken = true;
        mChanged.notify_all();
        if (!good) throw error;
    }
}

void Transfer::Serve(Communicator &lane) {
    for (;;) {
        LaneHeader header;
        const size_t count = lane.Read(reinterpret_cast<char *>(&header), sizeof(header));
        if (count == 0) return;
        if (count != sizeof(header) || !header.Valid()) throw std::string("malformed message of a lane");
        const auto transfer = Find(header.transfer, lane);
        if (header.kind == LaneHeader::Part) {
            if (transfer == nullptr) throw std::string("a part of a copy that has ended");
            transfer->Receive(lane, header.offset, header.size, header.packed);
        } else if (header.kind == LaneHeader::Fetch) {
            if (transfer != nullptr) {
                if (transfer->mToDevice) throw std::string("malformed copy: direction");
                transfer->Send(lane, header.packed != 0);
            }
            send(lane, LaneHeader::End, header.transfer, 0, 0);
            lane.Sync();
        } else {
            throw std::string("malformed message of a lane");
        }
    }
}
