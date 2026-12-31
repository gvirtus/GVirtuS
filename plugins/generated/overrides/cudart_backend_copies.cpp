/**
 * Large copies between the client and the device, through a ring of pinned
 * blocks: while one is on the network, another is on the bus of the GPU.
 */
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <gvirtus/backend/Streaming.h>
#include <gvirtus/common/Wire.h>

#include <algorithm>
#include <cstring>
#include <map>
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

/** One ring for each thread and context, kept for the next copies. */
Ring *ring_of(const BulkCopy &copy, std::uint64_t generation) {
    static thread_local std::map<CUcontext, Ring> rings;
    static thread_local std::uint64_t current_generation = 0;
    if (generation != current_generation) rings.clear();  // freed with their contexts
    current_generation = generation;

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
    Ring &ring = rings[context];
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

int mark(const BulkCopy &c, Ring &ring, int i) {
    const auto stream = reinterpret_cast<CUstream>(c.stream);
    const CUresult error = c.per_thread ? cuEventRecord_ptsz(ring.events[i], stream) : cuEventRecord(ring.events[i], stream);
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
    if (upload ? copy.size > s.payload || s.payload - copy.size > 256 : s.payload > 256) throw std::string("malformed copy");
    char rest[256];
    const size_t skipped = upload ? s.payload - copy.size : s.payload;
    if (skipped > 0) s.connection.ReadExact(rest, skipped);
    return copy;
}

size_t block_size(size_t size) { return std::min(kLargest, std::max(kSmallest, (size / 8 + 65535) & ~size_t{65535})); }

int upload(Streaming &s) {
    const BulkCopy copy = arguments(s, true);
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
}
