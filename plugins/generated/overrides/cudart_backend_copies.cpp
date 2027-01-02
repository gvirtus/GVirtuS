/**
 * Large copies between the client and the device, through a ring of pinned
 * blocks: while one is on the network, another is on the bus of the GPU.
 */
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gvirtus/backend/Streaming.h>
#include <gvirtus/backend/Transfer.h>
#include <gvirtus/common/Wire.h>

#include <algorithm>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

// The variants for the default stream of each thread, declared only on request.
extern "C" {
CUresult cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr, const void *, size_t, CUstream);
CUresult cuMemcpyDtoHAsync_v2_ptsz(void *, CUdeviceptr, size_t, CUstream);
CUresult cuEventRecord_ptsz(CUevent, CUstream);
cudaError_t cudaMemcpyAsync_ptsz(void *, const void *, size_t, cudaMemcpyKind, cudaStream_t);
}

using gvirtus::backend::Streaming;
using gvirtus::backend::Transfer;
using gvirtus::common::BulkCopy;

namespace {
constexpr int kBlocks = 4;
constexpr size_t kLargest = size_t{2} << 20, kSmallest = size_t{256} << 10;

struct Ring {
    char *data = nullptr;
    CUevent events[kBlocks] = {};
    bool busy[kBlocks] = {};
};

/** The special handles of the default streams are small integers. */
bool is_real(CUstream stream) { return reinterpret_cast<std::uintptr_t>(stream) > 2; }

/** The context in which the copy works, or null. */
CUcontext context_of(const BulkCopy &copy) {
    CUcontext context = nullptr;
    const auto stream = reinterpret_cast<CUstream>(copy.stream);
    if (is_real(stream)) {
        if (cuStreamGetCtx(stream, &context) != CUDA_SUCCESS) return nullptr;
    } else if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
        // First call of this thread: the runtime chooses its device now.
        void *probe = nullptr;
        if (copy.driver || cudaMallocHost(&probe, 64) != cudaSuccess) return nullptr;
        cudaFreeHost(probe);
        if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) return nullptr;
    }
    return context;
}

/** The rings of the threads that have ended, for the next ones: programs may start thousands. */
struct Spare {
    std::mutex mutex;
    std::uint64_t generation = 0;
    std::multimap<CUcontext, Ring> rings;
};
Spare &spare() {
    static auto *value = new Spare();
    return *value;
}
struct Rings {
    std::map<CUcontext, Ring> map;
    std::uint64_t generation = 0;
    ~Rings() {
        Spare &all = spare();
        std::lock_guard<std::mutex> lock(all.mutex);
        if (generation < all.generation) return;  // freed with their contexts
        if (generation > all.generation) all.rings.clear(), all.generation = generation;
        for (const auto &[context, ring] : map)  // what the device still reads stays busy: see wait()
            if (ring.data != nullptr) all.rings.emplace(context, ring);
    }
};

/** One ring for each thread and context, kept for the next copies. */
Ring *ring_of(const BulkCopy &copy, std::uint64_t generation) {
    static thread_local Rings mine;
    if (generation != mine.generation) mine.map.clear();  // freed with their contexts
    mine.generation = generation;

    const CUcontext context = context_of(copy);
    if (context == nullptr) return nullptr;
    Ring &ring = mine.map[context];
    if (ring.data == nullptr) {
        Spare &all = spare();
        std::lock_guard<std::mutex> lock(all.mutex);
        const auto found = all.generation == generation ? all.rings.find(context) : all.rings.end();
        if (found != all.rings.end()) {
            ring = found->second;
            all.rings.erase(found);
        }
    }
    if (ring.data == nullptr) {
        if (cuCtxPushCurrent(context) != CUDA_SUCCESS) return nullptr;
        void *data = nullptr;
        bool good = cuMemHostAlloc(&data, kBlocks * kLargest, 0) == CUDA_SUCCESS;
        for (CUevent &event : ring.events) good = good && cuEventCreate(&event, CU_EVENT_DISABLE_TIMING) == CUDA_SUCCESS;
        CUcontext ignored;
        cuCtxPopCurrent(&ignored);
        if (!good) return nullptr;
        ring.data = static_cast<char *>(data);
    }
    return &ring;
}

int start(const BulkCopy &c, bool upload, size_t offset, char *block, size_t size) {
    const auto stream = reinterpret_cast<CUstream>(c.stream);
    const CUdeviceptr device = c.device + offset;
    void *address = reinterpret_cast<void *>(device);
    if (c.driver) {
        if (upload)
            return c.per_thread ? cuMemcpyHtoDAsync_v2_ptsz(device, block, size, stream)
                                : cuMemcpyHtoDAsync_v2(device, block, size, stream);
        return c.per_thread ? cuMemcpyDtoHAsync_v2_ptsz(block, device, size, stream)
                            : cuMemcpyDtoHAsync_v2(block, device, size, stream);
    }
    void *target = upload ? address : block;
    const void *source = upload ? block : address;
    const auto kind = upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    return c.per_thread ? cudaMemcpyAsync_ptsz(target, source, size, kind, stream)
                        : cudaMemcpyAsync(target, source, size, kind, stream);
}

int record(const BulkCopy &c, CUevent event) {
    const auto stream = reinterpret_cast<CUstream>(c.stream);
    return c.per_thread ? cuEventRecord_ptsz(event, stream) : cuEventRecord(event, stream);
}

int mark(const BulkCopy &c, Ring &ring, int i) {
    const int error = record(c, ring.events[i]);
    ring.busy[i] = error == CUDA_SUCCESS;
    return error;
}

int wait(Ring &ring, int i) {
    if (!ring.busy[i]) return 0;
    ring.busy[i] = false;
    return cuEventSynchronize(ring.events[i]);
}

/** Reads the arguments; what remains of the payload is the content, if any. */
BulkCopy arguments(Streaming &s, bool upload) {
    char head[BulkCopy::kOffset + sizeof(BulkCopy)];
    if (s.payload < sizeof(head)) throw std::string("malformed copy");
    s.connection.ReadExact(head, sizeof(head));
    s.payload -= sizeof(head);
    BulkCopy copy;
    memcpy(&copy, head + BulkCopy::kOffset, sizeof(copy));
    const bool content = upload && copy.transfer == 0;
    if (content ? copy.size > s.payload || s.payload - copy.size > 256 : s.payload > 256) throw std::string("malformed copy");
    char rest[256];
    const size_t skipped = content ? s.payload - copy.size : s.payload;
    if (skipped > 0) s.connection.ReadExact(rest, skipped);
    return copy;
}

/** The ring of the copies that travel on the lanes. One for each context: a client makes one such copy at a time. */
struct WideRing {
    // Memory is pinned page by page, 64 MiB in 30 ms: more than the copy takes, for a program that makes only one. So it
    // grows by a piece when blocks are missing, which is rare: those just released are used again first.
    static constexpr size_t kPiece = size_t{16} << 20, kPieces = 4;
    static constexpr size_t kMost = 64;  // blocks
    // The device fills blocks faster than the lanes empty them: more than these only push each other out of the cache.
    static constexpr size_t kAhead = 16;
    std::vector<char *> pieces;
    std::vector<CUevent> events;
    std::deque<Transfer::Block> left;  // that the device may still be reading, after an asynchronous copy
    std::uint32_t part = 0;            // size of those

    size_t Blocks(size_t size) const { return std::min(kMost, pieces.size() * (kPiece / size)); }
    char *Address(size_t index, size_t size) const {
        const size_t each = kPiece / size;
        return pieces[index / each] + index % each * size;
    }
    /** One piece more, in the current context. The blocks in use do not move. */
    bool Grow() {
        void *data = nullptr;
        if (pieces.size() == kPieces || cuMemHostAlloc(&data, kPiece, 0) != CUDA_SUCCESS) return false;
        pieces.push_back(static_cast<char *>(data));
        return true;
    }
};
std::mutex wide_mutex;  // held during a copy

WideRing *wide_ring_of(const BulkCopy &copy, std::uint64_t generation) {
    static auto *rings = new std::map<CUcontext, WideRing>();
    static std::uint64_t current_generation = 0;
    if (generation != current_generation) rings->clear();
    current_generation = generation;
    const CUcontext context = context_of(copy);
    if (context == nullptr) return nullptr;
    WideRing &ring = (*rings)[context];
    // What the device has finished with is free. The blocks that an asynchronous copy still holds may stay so for long.
    while (!ring.left.empty() && cuEventQuery(ring.events[ring.left.front().index]) != CUDA_ERROR_NOT_READY)
        ring.left.pop_front();
    const size_t wanted = std::min(WideRing::kAhead, WideRing::kPiece / copy.part);
    if (ring.events.size() < WideRing::kMost || ring.Blocks(copy.part) < ring.left.size() + wanted) {
        if (cuCtxPushCurrent(context) != CUDA_SUCCESS) return nullptr;
        while (ring.Blocks(copy.part) < ring.left.size() + wanted && ring.Grow()) {
        }
        bool good = !ring.pieces.empty();
        while (good && ring.events.size() < WideRing::kMost) {
            CUevent event = nullptr;
            good = cuEventCreate(&event, CU_EVENT_DISABLE_TIMING) == CUDA_SUCCESS;
            if (good) ring.events.push_back(event);
        }
        CUcontext ignored;
        cuCtxPopCurrent(&ignored);
        if (!good) return nullptr;
    }
    return &ring;
}

/** The blocks that the device is using, in the order in which it will release them. */
struct InFlight {
    WideRing &ring;
    std::deque<Transfer::Block> blocks;

    /** True if the oldest is free now; waits for it if asked to. */
    bool Done(bool wait, int &error) {
        const CUevent event = ring.events[blocks.front().index];
        const CUresult result = wait ? cuEventSynchronize(event) : cuEventQuery(event);
        if (result == CUDA_ERROR_NOT_READY) return false;
        if (error == 0) error = result;
        return true;
    }
};

void to_device(const BulkCopy &copy, Transfer &transfer, InFlight &flight, int &error) {
    Transfer::Block block;
    auto reap = [&](bool wait) {
        if (!flight.Done(wait, error)) return false;
        transfer.Release(flight.blocks.front().index);
        flight.blocks.pop_front();
        return true;
    };
    while (transfer.Arrived(block)) {
        if (block.index < 0) continue;
        if (error == 0) error = start(copy, true, block.offset, flight.ring.Address(block.index, transfer.block_size()), block.size);
        if (error == 0) error = record(copy, flight.ring.events[block.index]);
        if (error == 0)
            flight.blocks.push_back(block);
        else {
            transfer.Fail();  // the lanes throw away the rest
            transfer.Release(block.index);
        }
        while (!flight.blocks.empty() && reap(false)) {
        }
        // Without free blocks nothing can arrive: the device is the slowest.
        while (!flight.blocks.empty() && !transfer.HasFree() && !transfer.HasArrived()) reap(true);
    }
    if (!copy.async)  // work submitted next to any stream must find the data
        while (!flight.blocks.empty()) reap(true);
}

void from_device(const BulkCopy &copy, Transfer &transfer, InFlight &flight, int &error) {
    for (std::uint64_t offset = 0; error == 0 && (offset < copy.size || !flight.blocks.empty());) {
        while (offset < copy.size && error == 0) {
            const int index = transfer.Free(flight.blocks.empty());
            if (index < 0) break;
            const Transfer::Block block{index, offset, std::min<std::uint64_t>(transfer.block_size(), copy.size - offset)};
            error = start(copy, false, offset, flight.ring.Address(index, transfer.block_size()), block.size);
            if (error == 0) error = record(copy, flight.ring.events[index]);
            if (error != 0) break;
            flight.blocks.push_back(block);
            offset += block.size;
        }
        if (error != 0) break;
        if (flight.blocks.empty()) throw std::string("a lane failed during a copy");
        flight.Done(true, error);
        if (error == 0) transfer.Ready(flight.blocks.front());
        flight.blocks.pop_front();
    }
    if (error != 0) transfer.Fail();
}

/** The content is not in the request: the lanes carry it. */
int by_lanes(Streaming &s, const BulkCopy &copy, bool upload) {
    if (copy.part < 4096 || copy.part > WideRing::kPiece) throw std::string("malformed copy");
    std::lock_guard<std::mutex> lock(wide_mutex);
    WideRing *ring = wide_ring_of(copy, s.generation);
    int error = ring == nullptr ? CUDA_ERROR_INVALID_CONTEXT : 0;
    std::vector<char *> blocks;
    std::vector<int> free;
    if (ring != nullptr) {
        const size_t count = ring->Blocks(copy.part);
        // The lanes write into the free blocks at once: those of the previous copies must not be among them. Wait only
        // for what is needed, since the stream of an asynchronous copy may be stopped for long.
        const size_t most = copy.part == ring->part ? count - std::min<size_t>(4, count) : 0;
        InFlight previous{*ring, {}};
        previous.blocks.swap(ring->left);
        int ignored = 0;
        while (!previous.blocks.empty() && previous.Done(previous.blocks.size() > most, ignored)) previous.blocks.pop_front();
        ring->left.swap(previous.blocks);
        ring->part = copy.part;
        std::vector<bool> used(count);
        for (const Transfer::Block &block : ring->left) used[block.index] = true;
        for (size_t i = 0; i < count; i++) {
            blocks.push_back(ring->Address(i, copy.part));
            if (!used[i]) free.push_back(static_cast<int>(i));
        }
        if (!upload && free.size() > WideRing::kAhead) free.resize(WideRing::kAhead);
    }
    const auto transfer = Transfer::Begin(copy.transfer, copy.size, upload, blocks, free, copy.part,
                                          [&s] { return !s.connection.PeerClosed(); });
    if (error != 0) transfer->Fail();
    try {
        if (ring == nullptr) {
            Transfer::Block ignored;
            while (upload && transfer->Arrived(ignored)) {
            }
        } else {
            InFlight flight{*ring, {}};
            upload ? to_device(copy, *transfer, flight, error) : from_device(copy, *transfer, flight, error);
            ring->left.insert(ring->left.end(), flight.blocks.begin(), flight.blocks.end());
        }
    } catch (...) {
        transfer->Fail();
        transfer->Finish();
        throw;
    }
    transfer->Finish();
    return error;
}

int lane(Streaming &s) {
    Transfer::Serve(s.connection);
    return 0;
}

size_t block_size(size_t size) { return std::min(kLargest, std::max(kSmallest, (size / 8 + 65535) & ~size_t{65535})); }

int upload(Streaming &s) {
    const BulkCopy copy = arguments(s, true);
    if (copy.transfer != 0) return by_lanes(s, copy, true);
    Ring *ring = ring_of(copy, s.generation);
    int error = ring == nullptr ? CUDA_ERROR_INVALID_CONTEXT : 0;
    static thread_local std::vector<char> discarded;
    if (ring == nullptr) discarded.resize(kLargest);
    const size_t step = block_size(copy.size);
    int i = 0;
    for (size_t offset = 0; offset < copy.size; offset += step, i = (i + 1) % kBlocks) {
        const size_t size = std::min<size_t>(step, copy.size - offset);
        char *block = ring == nullptr ? discarded.data() : ring->data + i * kLargest;
        if (ring != nullptr) {
            const int failed = wait(*ring, i);
            if (error == 0) error = failed;
        }
        s.connection.ReadExact(block, size);  // also after an error, to find the next request
        if (error == 0) error = start(copy, true, offset, block, size);
        if (error == 0) error = mark(copy, *ring, i);
    }
    // Work submitted next to any stream must find the data.
    if (!copy.async && ring != nullptr)
        for (int k = 0; k < kBlocks; k++) {
            const int failed = wait(*ring, k);
            if (error == 0) error = failed;
        }
    return error;
}

int download(Streaming &s) {
    const BulkCopy copy = arguments(s, false);
    if (copy.transfer != 0) return by_lanes(s, copy, false);
    Ring *ring = ring_of(copy, s.generation);
    if (ring == nullptr) return CUDA_ERROR_INVALID_CONTEXT;
    const size_t step = block_size(copy.size);
    const size_t blocks = (copy.size + step - 1) / step;
    auto size_of = [&](size_t b) { return std::min<size_t>(step, copy.size - b * step); };
    auto submit = [&](size_t b) {
        const int k = static_cast<int>(b % kBlocks);
        int error = wait(*ring, k);  // an upload may still be using it
        if (error == 0) error = start(copy, false, b * step, ring->data + k * kLargest, size_of(b));
        return error == 0 ? mark(copy, *ring, k) : error;
    };
    size_t submitted = 0;
    int error = 0;
    for (; submitted < std::min<size_t>(blocks, kBlocks) && error == 0; submitted++) error = submit(submitted);
    if (error == 0) error = wait(*ring, 0);
    if (error != 0) return error;
    s.reply(copy.size);
    for (size_t b = 0; b < blocks; b++) {
        const int k = static_cast<int>(b % kBlocks);
        if (b > 0 && wait(*ring, k) != 0) throw std::string("a copy failed after its first part");
        s.connection.Write(ring->data + k * kLargest, size_of(b));
        s.connection.Sync();
        if (submitted < blocks && submit(submitted++) != 0) throw std::string("a copy failed after its first part");
    }
    return 0;
}
}  // namespace

void register_copies() {
    Streaming::Routines()["gvirtusMemcpyUpload"] = upload;
    Streaming::Routines()["gvirtusMemcpyDownload"] = download;
    Streaming::Routines()[gvirtus::common::kLaneRoutine] = lane;
}
